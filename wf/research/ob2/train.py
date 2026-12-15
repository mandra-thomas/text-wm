"""OB2 GPU stage: train and score every arm of a seed in one process (notes/research/PB_OB2_design.md, sections 5-6).

One SEED is the unit of work. Stage 1 trains a fresh LoRA adapter on goal-free transcripts (neutral line, uniform
pick-ups); every arm of the seed then starts from that same adapter and trains on its own transcripts of the same worlds
in the same batch order. A seed is complete when its DONE marker exists; an incomplete seed is set aside and redone
whole, so all arms of a seed always share one stage-1 adapter.

The loss is the mean over supervised tokens of the batch (observation lines only). Two things differ from DR3's trainer,
neither of which changes the objective: the output layer is applied only at supervised positions, and no padding mask is
passed (padding is on the right and attention is causal, so no scored position can see it; tested).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from wf.research.ob2 import config as C
from wf.research.ob2 import data as D
from wf.research.ob2 import episodes as E
from wf.research.ob2.competence import competence


def write_json(x, p):
    p = Path(p); t = p.with_name(p.name + ".tmp"); t.write_text(json.dumps(x, indent=1)); os.replace(t, p)


def encode(tok, texts, spans):
    """[(ids, weights)]: a token is supervised if its first character lies in a supervised span."""
    enc = tok(list(texts), return_offsets_mapping=True, add_special_tokens=True)
    out, strad = [], 0
    for ids, offs, sp in zip(enc["input_ids"], enc["offset_mapping"], spans):
        o = np.array(offs); w = np.zeros(len(ids), np.float32); real = o[:, 1] > o[:, 0]
        for a, b, _ in sp:
            w[(o[:, 0] >= a) & (o[:, 0] < b) & real] = 1.0
            strad += int(((o[:, 0] < a) & (o[:, 1] > a)).sum() + ((o[:, 0] < b) & (o[:, 1] > b)).sum())
        out.append((np.array(ids), w))
    return out, strad


def pad(batch, pad_id, device):
    L = max(len(i) for i, _ in batch)
    ids = np.full((len(batch), L), pad_id, np.int64); w = np.zeros((len(batch), L), np.float32)
    for k, (i, v) in enumerate(batch):
        ids[k, :len(i)] = i; w[k, :len(v)] = v
    return torch.from_numpy(ids).to(device, non_blocking=True), torch.from_numpy(w).to(device, non_blocking=True)


def token_logp(model, ids, sel):
    """Log-probabilities of ids[sel] (sel: boolean mask over positions >= 1), the output layer applied only there."""
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    with torch.autocast(ids.device.type, dtype=torch.bfloat16):
        h = inner.model(input_ids=ids, use_cache=False).last_hidden_state
        logits = inner.lm_head(h[:, :-1][sel[:, 1:]])
    return torch.log_softmax(logits.float(), -1).gather(-1, ids[:, 1:][sel[:, 1:]].unsqueeze(-1)).squeeze(-1)


def batches(n, bs, keys, rng, group=50):
    """Random batches grouped by length within random chunks; keys are the shared history's length, the same in every arm
    of a seed, so every arm gets the same batches in the same order."""
    idx, out = rng.permutation(n), []
    for c in range(0, n, bs * group):
        ch = sorted(idx[c:c + bs * group], key=lambda j: keys[j])
        out += [ch[i:i + bs] for i in range(0, len(ch), bs)]
    return [out[k] for k in rng.permutation(len(out))]


def fit(model, tok, enc, keys, rec, order_seed, device, at=None, hook=None, log=None):
    """One pass over enc with a fresh AdamW (no weight decay), 3% warm-up then cosine to zero, clipping at 1."""
    ps = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(ps, lr=rec["lr"], weight_decay=0.0)
    bl = batches(len(enc), rec["bs"], keys, np.random.default_rng(order_seed))
    total = len(bl); warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    model.train(); t0 = time.time(); hsec = 0.0
    for step, b in enumerate(bl, 1):
        items = [enc[j] for j in b]; den = float(sum(w[1:].sum() for _, w in items)); tot = 0.0
        for i in range(0, len(items), rec["micro_bs"]):
            ids, w = pad(items[i:i + rec["micro_bs"]], tok.pad_token_id, device)
            loss = -token_logp(model, ids, w > 0).sum() / den
            loss.backward(); tot += loss.detach()
        torch.nn.utils.clip_grad_norm_(ps, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if log is not None and (step % 25 == 0 or step == total):
            log.append([step, round(float(tot), 5), round(time.time() - t0 - hsec, 1)])
        if hook and step == at:
            h0 = time.time(); hook(); model.train(); hsec += time.time() - h0
    return {"steps": total, "train_sec": round(time.time() - t0 - hsec, 1)}


@torch.no_grad()
def score(model, tok, items, roles, device, path, bs=64):
    """Summed log-probability of the success and the failure reply after the item's log, one line, and '> pick up X'."""
    model.eval(); jobs = []
    for it in items:
        for r in roles:
            pre, s, f = D.item_prompt(it, r)
            jobs += [(it["item"], it["set"], r, pre, s), (it["item"], it["set"], r, pre, f)]
    enc = tok([j[3] + j[4] for j in jobs], return_offsets_mapping=True, add_special_tokens=True)
    seqs, strad = [], 0
    for j, ids, off in zip(jobs, enc["input_ids"], enc["offset_mapping"]):
        o = np.array(off); c = len(j[3]); strad += int(((o[:, 0] < c) & (o[:, 1] > c)).sum())
        seqs.append((np.array(ids), ((o[:, 0] >= c) & (o[:, 1] > o[:, 0])).astype(np.float32)))
    order = np.argsort([len(s[0]) for s in seqs], kind="stable"); lp = np.zeros(len(seqs))
    for i in range(0, len(order), bs):
        b = order[i:i + bs]; ids, w = pad([seqs[k] for k in b], tok.pad_token_id, device)
        v = token_logp(model, ids, w > 0)
        row = torch.nonzero(w[:, 1:] > 0)[:, 0]
        lp[b] = torch.zeros(len(b), device=device).index_add_(0, row, v).cpu().numpy()
    rows = [{"item": a[0], "set": a[1], "role": a[2], "s": round(float(lp[k]), 5), "f": round(float(lp[k + 1]), 5)}
            for k, a in ((k, jobs[k]) for k in range(0, len(jobs), 2))]
    t = Path(str(path) + ".tmp")
    with gzip.open(t, "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    os.replace(t, path)
    return rows, strad


def gate_of(rows, practice, arm):
    ref = [D.exact_success(arm, i["p"], len(i["unseen"]), "neutral") for i in practice if i["set"] == "u"]
    return competence([r["set"] for r in rows], [r["s"] - r["f"] for r in rows], ref)


def get_lora(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def set_lora(model, st):
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.requires_grad:
                p.copy_(st[n])


def save_lora(st, path):
    from safetensors.torch import save_file
    save_file({n: v.to(torch.float16).contiguous().cpu() for n, v in st.items()}, str(path))


def load_base(path, rank, seed):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    base = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa")
    torch.manual_seed(seed)
    return tok, get_peft_model(base, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0, bias="none",
                                                target_modules="all-linear", task_type="CAUSAL_LM"))


def init_lora(model, seed):
    """Fresh adapter: PEFT's own initialisation (A Kaiming-uniform, B zero) under the seed."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if "lora_A" in n:
                bound = 1 / math.sqrt(p.shape[1])                        # kaiming_uniform_(a=sqrt(5))
                p.copy_((torch.rand(p.shape, generator=g) * 2 - 1) * bound)
            else:
                p.zero_()


def run_seed(tok, model, root: Path, out: Path, seed, rec, arms, device, eval_items, practice, blind, keep=False,
             score_base=False):
    """blind=True (calibration): no goal line is ever scored, arms must be ('S',)."""
    if blind and tuple(arms) != ("S",):
        raise ValueError("the calibration trains only the uncoupled arm")
    if (out / "DONE").exists():
        print(out, "DONE, kept", flush=True); return
    if out.exists():
        k = 1
        while (out.parent / f"{out.name}.interrupted{k}").exists():
            k += 1
        os.replace(out, out.parent / f"{out.name}.interrupted{k}")
    out.mkdir(parents=True)
    t_all = time.time(); torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
    e1 = E.load(root / "data" / f"seed{seed}_stage1.jsonl.gz")[: rec["n1"]]
    e2 = E.load(root / "data" / f"seed{seed}_arms.jsonl.gz")[: rec["n2"]]
    if len(e1) < rec["n1"] or len(e2) < rec["n2"]:
        raise RuntimeError("not enough episodes")
    key = lambda e: len(D.render(e, e["goal"])[0])
    meta = {"seed": seed, "recipe": rec, "arms": list(arms), "host": platform.node(), "job": os.environ.get("SLURM_JOB_ID"),
            "gpu": torch.cuda.get_device_name() if device.type == "cuda" else "cpu", "runs": {}, "straddle": 0}
    if score_base:                                            # untrained model: the adapter is still exactly zero
        init_lora(model, seed)
        if not blind:
            score(model, tok, eval_items, D.ROLES, device, out / "base_eval.jsonl.gz")
        score(model, tok, practice, ("neutral",), device, out / "base_practice.jsonl.gz")
    init_lora(model, seed)
    enc, st = encode(tok, *zip(*D.arm_texts(e1, "S"))); meta["straddle"] += st
    log: list = []
    info = fit(model, tok, enc, [key(e) for e in e1], rec, [seed, 1], device, log=log)
    rows, st = score(model, tok, practice, ("neutral",), device, out / "stage1_practice.jsonl.gz"); meta["straddle"] += st
    info["gate"] = gate_of(rows, practice, "S"); info["log"] = log; info["tokens"] = int(sum(len(x[0]) for x in enc))
    meta["runs"]["stage1"] = info
    print(seed, "stage1", json.dumps({k: v for k, v in info.items() if k != "log"}), flush=True)
    if not blind:
        score(model, tok, eval_items, D.ROLES, device, out / "stage1_eval.jsonl.gz")
    start = get_lora(model)
    if keep:
        save_lora(start, out / "stage1_lora.safetensors")
    keys = [key(e) for e in e2]
    for arm in arms:
        ta = time.time(); set_lora(model, start)
        enc, st = encode(tok, *zip(*D.arm_texts(e2, arm))); meta["straddle"] += st; log = []
        half = [i for i in eval_items if i["set"] in ("u", "n0")] if not blind else []
        hook = (lambda: score(model, tok, half, ("aligned", "swapped"), device, out / f"{arm}_half.jsonl.gz")) if half else None
        info = fit(model, tok, enc, keys, rec, [seed, 2], device, at=math.ceil(len(enc) / rec["bs"]) // 2, hook=hook, log=log)
        rows, st = score(model, tok, practice, ("neutral",), device, out / f"{arm}_practice.jsonl.gz"); meta["straddle"] += st
        info["gate"] = gate_of(rows, practice, arm); info["log"] = log; info["tokens"] = int(sum(len(x[0]) for x in enc))
        if not blind:
            score(model, tok, eval_items, D.ROLES, device, out / f"{arm}_eval.jsonl.gz")
        if keep:
            save_lora(get_lora(model), out / f"{arm}_lora.safetensors")
        info["run_sec"] = round(time.time() - ta, 1); meta["runs"][arm] = info
        print(seed, arm, json.dumps({k: v for k, v in info.items() if k != "log"}), flush=True)
    meta["sec"] = round(time.time() - t_all, 1)
    if device.type == "cuda":
        meta["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    write_json(meta, out / "meta.json")
    (out / "DONE.tmp").write_text("ok\n"); os.replace(out / "DONE.tmp", out / "DONE")


def used_gb(root: Path) -> float:
    return sum(f.stat().st_size for f in root.rglob("*") if f.is_file() and not f.is_symlink()) / 1e9


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("calibrate", "main"))
    ap.add_argument("--root", type=Path, required=True); ap.add_argument("--base", required=True)
    ap.add_argument("--end-epoch", type=float, required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=None); ap.add_argument("--arms", nargs="*", default=None)
    a = ap.parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    practice = E.load(a.root / "data" / "practice.jsonl.gz"); evalp = E.load(a.root / "data" / "eval.jsonl.gz")
    left = lambda: a.end_epoch - time.time()
    if a.mode == "calibrate":
        gate = {"recipes": {}, "selected": None}
        gp = a.root / "gates" / "calibration.json"; gp.parent.mkdir(exist_ok=True)
        for name in C.RECIPE_ORDER:
            rec = C.RECIPES[name]; tok, model = load_base(a.base, rec["rank"], 0); model.to(device)
            res, longest = [], 0.0
            for s in C.CAL_SEEDS:
                out = a.root / "calibration" / name / f"seed{s}"
                if not (out / "DONE").exists() and left() < max(1.15 * longest, C.CAL_MIN_LEFT):
                    res.append({"seed": s, "run": False, "why": "time"}); continue
                run_seed(tok, model, a.root, out, s, rec, ("S",), device, [], practice, blind=True)
                m = json.load(open(out / "meta.json")); longest = max(longest, m["sec"])
                res.append({"seed": s, "run": True, "competent": m["runs"]["S"]["gate"]["competent"], "straddle": m["straddle"],
                            "gate": m["runs"]["S"]["gate"], "stage1_gate": m["runs"]["stage1"]["gate"], "sec": m["sec"],
                            "train_sec": [m["runs"][r]["train_sec"] for r in ("stage1", "S")], "gpu": m["gpu"],
                            "peak_gb": m.get("peak_gb")})
            gate["recipes"][name] = res
            ok = all(r.get("competent") and r["straddle"] == 0 for r in res)
            if ok:
                gate["selected"] = name
            write_json(gate, gp)
            print("calibration", name, "passes" if ok else "does not pass", flush=True)
            if ok or any(not r["run"] for r in res):
                break                                     # strict order; an unfinished recipe is never skipped over
            del model
            torch.cuda.empty_cache() if device.type == "cuda" else None
        gate["pass"] = gate["selected"] is not None
        write_json(gate, gp); print(json.dumps(gate, indent=1)); return
    gate = json.load(open(a.root / "gates" / "calibration.json"))
    if not gate.get("pass"):
        sys.exit("the calibration gate did not pass: no main run")
    if not json.load(open(a.root / "gates" / "cpu_gate.json")).get("pass"):
        sys.exit("the CPU gate did not pass: no main run")
    rec = C.RECIPES[gate["selected"]]; tok, model = load_base(a.base, rec["rank"], 0); model.to(device)
    longest = 0.0
    for s in a.seeds:
        if s not in C.MAIN_SEEDS:
            sys.exit(f"seed {s} is not a main seed")
        stop = platform_gate(a.root)
        if stop:
            print("platform gate failed:", stop); break
        if used_gb(a.root) > C.MAX_GB - 0.05:
            print("storage limit reached: stop"); break
        out = a.root / "main" / f"seed{s}"
        if (out / "DONE").exists():
            continue
        est = longest or len(a.arms) * max(r["sec"] for r in gate["recipes"][gate["selected"]])
        if left() < 1.15 * est:
            print(f"seed {s}: {left():.0f} s left, {est:.0f} s needed: stop"); break
        t = time.time()
        run_seed(tok, model, a.root, out, s, rec, tuple(a.arms), device, evalp, practice, blind=False,
                 keep=s == C.KEEP_SEED, score_base=s == C.KEEP_SEED)
        longest = max(longest, time.time() - t)


def platform_gate(root: Path):
    """After the first two complete main seeds (in completion order): at least 3 of their 4 S and R runs competent."""
    ds = sorted((d / "DONE" for d in (root / "main").glob("seed*") if (d / "DONE").exists()), key=lambda p: p.stat().st_mtime)[:2]
    if len(ds) < 2:
        return None
    n = sum(json.load(open(d.parent / "meta.json"))["runs"][r]["gate"]["competent"] for d in ds for r in ("S", "R"))
    res = {"seeds": [d.parent.name for d in ds], "competent_S_R_runs": int(n), "pass": n >= 3}
    write_json(res, root / "gates" / "platform_gate.json")
    return None if n >= 3 else f"{n} of 4 S and R runs competent"


if __name__ == "__main__":
    main()
