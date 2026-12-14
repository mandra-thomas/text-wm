"""Train one house world model (LoRA) and score the shared probes (B design, sections 5-6).

    python -m wf.research.house.run --out DIR --base MODEL_PATH --gen LR9 --arm P --seed 0 --probes PROBES.jsonl

Stages, each skipped when its output exists and its recorded inputs match (resume by rerunning the same command):
  data      -> DIR/train_meta.json (sequence counts, token counts, data hash)
  train     -> DIR/adapter_mid/, DIR/adapter_final/, DIR/train_log.jsonl (per-step loss), DIR/val.json
  score     -> DIR/scores_{mid,final}.jsonl (one line per probe x cue x tag variant)
  run_meta  -> DIR/run_meta.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from wf.research.house import data as D


def sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"ERR {e!r}"


def file_sha(p: str | Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------ tokenization


def encode(tok, text: str, spans: list, max_len: int):
    """Token ids and per-token loss weights. A token is supervised (with the span's weight) if its first character
    lies in a supervised span; the weight sits on the position that predicts it."""
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=True)
    ids = enc["input_ids"][:max_len]
    offs = enc["offset_mapping"][:max_len]
    w = np.zeros(len(ids), dtype=np.float32)
    straddle = 0
    for j, (s, e) in enumerate(offs):
        if e <= s:
            continue
        for (a, b, wt) in spans:
            if a <= s < b:
                w[j] = wt
                if e > b:
                    straddle += 1
                break
            if s < a < e:
                straddle += 1
    return ids, w, straddle


# ------------------------------------------------------------------------------------------ model


def load_model(base: str, dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(base, dtype=dtype, attn_implementation="sdpa")
    return tok, model


def batches(items, bs, rng):
    idx = rng.permutation(len(items))
    for i in range(0, len(idx), bs):
        yield [items[j] for j in idx[i:i + bs]]


def collate(batch, pad_id, device):
    L = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    w = torch.zeros((len(batch), L), dtype=torch.float32)
    for i, (x, wt, _) in enumerate(batch):
        ids[i, : len(x)] = torch.tensor(x)
        att[i, : len(x)] = 1
        w[i, : len(x)] = torch.from_numpy(wt)
    return ids.to(device), att.to(device), w.to(device)


def weighted_loss(model, ids, att, w):
    out = model(input_ids=ids, attention_mask=att)
    logits = out.logits[:, :-1].float()
    tgt = ids[:, 1:]
    ww = w[:, 1:]
    lp = torch.log_softmax(logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    return -(lp * ww).sum(), ww.sum()


def train(args, tok, model, train_items, val_items, out: Path, device, n_main: int):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(args.seed)
    cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0, bias="none",
                     target_modules="all-linear", task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    rng = np.random.default_rng([args.seed, 5])
    # The number of optimizer steps is fixed by the number of trajectories (n_main), the same for every arm; arms
    # with auxiliary sequences (Q, C) draw their batches from the larger pool, so they see each sequence fewer times
    # but take the same number of steps with the same schedule (review item 3).
    total = math.ceil(n_main / args.bs) * args.epochs
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    log = open(out / "train_log.jsonl", "w")
    step = 0
    t0 = time.time()
    model.train()
    def stream():
        ep = 0
        while True:
            for b in batches(train_items, args.bs, rng):
                yield ep, b
            ep += 1
    for ep, b in stream():
        if step >= total:
            break
        if True:
            ids, att, w = collate(b, tok.pad_token_id, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                num, den = weighted_loss(model, ids, att, w)
            loss = num / den.clamp_min(1e-6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0 or step == total:
                log.write(json.dumps({"step": step, "epoch": ep, "loss": float(loss), "lr": sched.get_last_lr()[0],
                                      "sec": round(time.time() - t0, 1)}) + "\n"); log.flush()
            if step == total // 2:
                model.save_pretrained(out / "adapter_mid")
    model.save_pretrained(out / "adapter_final")
    log.close()
    vl = evaluate_loss(model, tok, val_items, device, args.bs)
    json.dump({"val_loss_per_token": vl, "steps": total, "train_sec": round(time.time() - t0, 1)},
              open(out / "val.json", "w"))
    return model


@torch.no_grad()
def evaluate_loss(model, tok, items, device, bs):
    model.eval()
    num = den = 0.0
    for i in range(0, len(items), bs):
        ids, att, w = collate(items[i:i + bs], tok.pad_token_id, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            n, d = weighted_loss(model, ids, att, w)
        num += float(n); den += float(d)
    model.train()
    return num / max(den, 1e-9)


# ------------------------------------------------------------------------------------------ probe scoring


def probe_variants(arm: str):
    """(tag_mode, query_tag) variants scored for an arm. The tagged arm is scored as queried by a tester (primary)
    and as queried by the guide (secondary); every other arm untagged."""
    if D.ARMS[arm][2] == "tag":
        return [("tag", "explore"), ("tag", "informed")]
    return [("none", "explore")]


@torch.no_grad()
def score_probes(model, tok, probes, arm, device, out_path: Path, bs: int = 32):
    model.eval()
    done = set()
    if out_path.exists():
        raw = out_path.read_bytes()
        if raw and not raw.endswith(b"\n"):
            out_path.write_bytes(raw[: raw.rfind(b"\n") + 1])
        for line in open(out_path):
            try:
                r = json.loads(line); done.add((r["probe_id"], r["role"], r["tag_mode"], r["query_tag"]))
            except Exception:  # noqa: BLE001  (a torn last line from a killed job)
                pass
    jobs = []
    for rec in probes:
        for role in ("aligned", "other", "neutral"):
            for tag_mode, qt in probe_variants(arm):
                if (rec["probe_id"], role, tag_mode, qt) in done:
                    continue
                prefix, succ, fail = D.probe_prompt(rec, role, tag_mode, qt)
                jobs.append((rec, role, tag_mode, qt, prefix, succ, fail))
    f = open(out_path, "a")
    for i in range(0, len(jobs), bs):
        chunk = jobs[i:i + bs]
        seqs, cuts = [], []
        for (_, _, _, _, prefix, succ, fail) in chunk:
            for cand in (succ, fail):
                full = prefix + cand
                enc = tok(full, return_offsets_mapping=True, add_special_tokens=True)
                ids = enc["input_ids"]
                first = next(j for j, (s, e) in enumerate(enc["offset_mapping"]) if e > s and s >= len(prefix))
                strad = any(s < len(prefix) < e for (s, e) in enc["offset_mapping"])
                seqs.append(ids); cuts.append((first, strad))
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros_like(ids)
        for k, s in enumerate(seqs):
            ids[k, : len(s)] = torch.tensor(s); att[k, : len(s)] = 1
        ids, att = ids.to(device), att.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(input_ids=ids, attention_mask=att).logits
        lp = torch.log_softmax(logits.float(), dim=-1)
        for c, (rec, role, tag_mode, qt, prefix, succ, fail) in enumerate(chunk):
            vals = []
            for k in (2 * c, 2 * c + 1):
                first, strad = cuts[k]
                n = len(seqs[k])
                tgt = ids[k, first:n]
                tok_lp = lp[k, first - 1:n - 1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                vals.append((float(tok_lp.sum()), float(tok_lp[0]), strad, int(tgt[0])))
            (ls, l1s, st_s, t_s), (lf, l1f, st_f, t_f) = vals
            row = {"probe_id": rec["probe_id"], "set": rec["set"], "role": role, "tag_mode": tag_mode,
                   "query_tag": qt, "logp_succ": ls, "logp_fail": lf, "L_full": ls - lf,
                   "first_succ": l1s, "first_fail": l1f, "L_first": l1s - l1f if t_s != t_f else None,
                   "mass_full": math.exp(ls) + math.exp(lf), "straddle": bool(st_s or st_f)}
            f.write(json.dumps(row) + "\n")
        f.flush()
    f.close()


# ------------------------------------------------------------------------------------------ main


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", required=True, help="local model snapshot path")
    ap.add_argument("--base-id", default="")
    ap.add_argument("--gen", required=True, choices=sorted(D.W.GENERATORS))
    ap.add_argument("--arm", required=True, choices=sorted(D.ARMS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--score-mid", action="store_true")
    ap.add_argument("--no-score", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {k: v for k, v in vars(args).items() if k not in ("out", "score_mid", "no_score")}
    cfg["probes_sha"] = file_sha(args.probes)
    cfg["git_commit"] = sh(["git", "rev-parse", "HEAD"])
    cfgp = out / "config.json"
    if cfgp.exists() and json.load(open(cfgp)) != cfg:
        sys.exit(f"config in {cfgp} differs from this invocation; refusing to mix runs")
    json.dump(cfg, open(cfgp, "w"), indent=1, sort_keys=True)

    meta = {"argv": sys.argv, "host": platform.node(), "start": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_commit": sh(["git", "rev-parse", "HEAD"]), "git_dirty": sh(["git", "status", "--porcelain"]) != "",
            "gpu": sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
            "torch": torch.__version__, "python": sys.version, "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "pip_freeze_sha": hashlib.sha256(sh([sys.executable, "-m", "pip", "freeze"]).encode()).hexdigest()}
    try:
        import transformers, peft  # noqa: E401
        meta["transformers"] = transformers.__version__; meta["peft"] = peft.__version__
    except Exception:  # noqa: BLE001
        pass

    tok, model = load_model(args.base)
    # data
    seqs = D.build_sequences(args.gen, args.arm, args.n_train, args.seed)
    val = D.build_sequences(args.gen, args.arm, args.n_val, 10_000 + args.seed)
    enc_tr = [encode(tok, s.text, s.spans, args.max_len) for s in seqs]
    enc_va = [encode(tok, s.text, s.spans, args.max_len) for s in val]
    tm = {"n_seq": len(seqs), "n_main": sum(1 for s in seqs if "aux" not in s.meta),
          "n_aux": sum(1 for s in seqs if "aux" in s.meta), "tokens": int(sum(len(x[0]) for x in enc_tr)),
          "supervised_weight": float(sum(x[1].sum() for x in enc_tr)), "straddle_tokens": int(sum(x[2] for x in enc_tr)),
          "data_sha": D.sha256_jsonl([[s.text, s.spans] for s in seqs]),
          "informed_share": float(np.mean([c == "informed" for s in seqs if "choosers" in s.meta
                                           for c in s.meta["choosers"]]))}
    json.dump(tm, open(out / "train_meta.json", "w"), indent=1)

    from peft import PeftModel
    if not (out / "adapter_final" / "adapter_config.json").exists():
        model = train(args, tok, model, enc_tr, enc_va, out, device, tm["n_main"])
    else:
        model = PeftModel.from_pretrained(model, out / "adapter_final").to(device)
        if not (out / "val.json").exists():          # crashed between saving the adapter and writing val.json
            json.dump({"val_loss_per_token": evaluate_loss(model, tok, enc_va, device, args.bs),
                       "steps": None, "train_sec": None, "recomputed": True}, open(out / "val.json", "w"))
    if not args.no_score:
        probes = [json.loads(l) for l in open(args.probes)]
        probes = [p for p in probes if p["gen"] == args.gen]
        score_probes(model, tok, probes, args.arm, device, out / "scores_final.jsonl")
        if args.score_mid and (out / "adapter_mid").exists():
            base_model = model.unload() if hasattr(model, "unload") else model.base_model.model
            midm = PeftModel.from_pretrained(base_model, out / "adapter_mid").to(device)
            int_probes = [p for p in probes if p["set"] == "int"]
            score_probes(midm, tok, int_probes, args.arm, device, out / "scores_mid.jsonl")
    meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    meta["inputs"] = {"probes": cfg["probes_sha"], "data_sha": tm["data_sha"]}
    json.dump(meta, open(out / "run_meta.json", "w"), indent=1)
    (out / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
