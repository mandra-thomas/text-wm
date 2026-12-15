"""Train one OB run (Qwen3-1.7B-Base, LoRA, DR3's recipe D3: directly from the base model) on one arm's transcripts of
one seed's base episodes, and score the OB probes at the intermediate checkpoints and at the end.

    python -m wf.research.ob.run --out DIR --base SNAP --arm S --seed 1701 \
        --episodes EP.jsonl.gz --val-episodes VAL.jsonl.gz --eval PROBES_EVAL.jsonl --practice PROBES_PRACTICE.jsonl \
        [--eval-roles all|neutral|none] [--ckpt-fracs 0.25 0.5] [--no-keep-adapter]

Practice probes are always scored on the neutral line only (the competence gates read them); evaluation probes on the
lines named by --eval-roles ("none" in the contrast-blind smoke). Tokenization, loss (observation lines only), LoRA
configuration (rank 32, every linear layer, alpha 64, no dropout), optimizer (AdamW, no weight decay), schedule
(cosine, 3% warm-up), batch size 64, two epochs, gradient clipping at 1 and the batch-order seed are DR3's
(wf.research.dr3.run.train). Three changes, all for OB's longer transcripts (about 400 tokens against DR3's 80): batches
are grouped by length (`length_grouped_batches`), each batch is processed in micro-batches of 16 with gradient
accumulation (the same gradient: every micro-batch's loss is divided by the whole batch's supervised weight), and the
scorer is OB's. Resume:
rerunning the same command continues from what exists (a finished adapter is reloaded and only missing scores are
computed); a run is complete when DONE exists.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

from wf.research.b2 import run as B2R             # write_json, keep_bf16 (frozen)
from wf.research.house import run as HR           # encode, collate, weighted_loss, batches, load_model, ... (frozen)
from wf.research.ob import config as C
from wf.research.ob import data as D
from wf.research.ob import episodes as EP       # read() only (no MiniGrid import at module level)
from wf.research.ob import score as SC

EVAL_ROLES = {"all": SC.ALL_ROLES, "neutral": SC.NEUTRAL_ONLY, "none": ()}


def read_jsonl(p) -> list[dict]:
    return [json.loads(l) for l in open(p)]


def score_all(model, tok, device, out: Path, tag: str, evalp, practice, eval_roles):
    if practice:
        SC.score_probes(model, tok, practice, device, out / f"scores_{tag}_practice.jsonl", roles=SC.NEUTRAL_ONLY)
    if evalp and eval_roles:
        SC.score_probes(model, tok, evalp, device, out / f"scores_{tag}_eval.jsonl", roles=eval_roles)


def length_grouped_batches(items, bs: int, rng, keys, group: int = 50):
    """DR3's random batches, grouped by length to cut padding (OB's transcripts are 4 to 5 times longer): a random
    permutation (as HR.batches) is cut into chunks of bs * group items, each chunk is sorted by `keys` and cut into
    batches, and the batches are put in a random order. Every item is used once per epoch, as in HR.batches. The keys
    are the lengths of the shared history (the same in every arm of a seed), so every arm of a seed gets the same
    batches (review finding 10); ties keep the permutation's order."""
    idx = rng.permutation(len(items))
    out = []
    for c in range(0, len(idx), bs * group):
        chunk = sorted(idx[c:c + bs * group], key=lambda j: keys[j])
        out += [chunk[i:i + bs] for i in range(0, len(chunk), bs)]
    for k in rng.permutation(len(out)):
        yield [items[j] for j in out[k]]


def train(args, tok, model, train_items, val_items, out: Path, device, n_main, evalp, practice, eval_roles, sort_keys):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(args.seed)
    cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0, bias="none",
                     target_modules="all-linear", task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    rng = np.random.default_rng([args.seed, 5, 1])
    total = math.ceil(n_main / args.bs) * args.epochs
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    ckpts = sorted({max(1, int(round(f * total))) for f in args.ckpt_fracs})
    log = open(out / "train_log.jsonl", "w")
    step, t0, ck_sec = 0, time.time(), 0.0
    model.train()

    def stream():
        ep = 0
        while True:
            for b in length_grouped_batches(train_items, args.bs, rng, sort_keys):
                yield ep, b
            ep += 1
    for ep, b in stream():
        if step >= total:
            break
        den = max(float(sum(x[1][1:].sum() for x in b)), 1e-6)    # the batch's supervised weight (DR3's denominator)
        num_total = 0.0
        for i in range(0, len(b), args.micro_bs):                   # accumulation: the same gradient as one batch
            ids, att, w = HR.collate(b[i:i + args.micro_bs], tok.pad_token_id, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                num, _ = HR.weighted_loss(model, ids, att, w)
            (num / den).backward()
            num_total += float(num)
        loss = torch.tensor(num_total / den)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        step += 1
        if step % 20 == 0 or step == total:
            log.write(json.dumps({"step": step, "epoch": ep, "loss": float(loss), "lr": sched.get_last_lr()[0],
                                  "sec": round(time.time() - t0, 1)}) + "\n"); log.flush()
        if step in ckpts:
            tc = time.time()
            score_all(model, tok, device, out, f"ckpt{step}", [p for p in evalp if p["set"] in C.CKPT_SETS],
                      practice, eval_roles)                                                # sets eval()
            model.train()
            ck_sec += time.time() - tc
    model.save_pretrained(out / "adapter_final")
    log.close()
    vl = HR.evaluate_loss(model, tok, val_items, device, args.micro_bs)
    B2R.write_json({"val_loss_per_token": vl, "steps": total, "train_sec": round(time.time() - t0 - ck_sec, 1),
                    "ckpt_score_sec": round(ck_sec, 1), "ckpt_steps": ckpts}, out / "val.json")
    return model


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--base-id", default="Qwen/Qwen3-1.7B-Base")
    ap.add_argument("--fetch-record", default=None, help="the job's fetch_record.json (FAM's fetch)")
    ap.add_argument("--base-only", action="store_true",
                    help="score the untrained base model (no training; review finding 6) and stop")
    ap.add_argument("--arm", required=True, choices=sorted(C.ARMS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--val-episodes", required=True)
    ap.add_argument("--eval", default=None)
    ap.add_argument("--practice", default=None)
    ap.add_argument("--eval-roles", choices=sorted(EVAL_ROLES), default="all")
    ap.add_argument("--n-train", type=int, default=C.N_TRAIN)
    ap.add_argument("--epochs", type=int, default=C.RECIPE["epochs"])
    ap.add_argument("--bs", type=int, default=C.RECIPE["bs"])
    ap.add_argument("--micro-bs", type=int, default=C.RECIPE["micro_bs"])
    ap.add_argument("--lr", type=float, default=C.RECIPE["lr"])
    ap.add_argument("--lora-r", type=int, default=C.RECIPE["lora_r"])
    ap.add_argument("--max-len", type=int, default=C.RECIPE["max_len"])
    ap.add_argument("--ckpt-fracs", type=float, nargs="*", default=list(C.CKPT_FRACS))
    ap.add_argument("--keep-adapter", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args(argv)
    t_start = time.time()
    if args.eval_roles != "none" and args.arm != "S" and args.eval is None:
        sys.exit("a treatment arm needs --eval")
    eval_roles = EVAL_ROLES[args.eval_roles]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        print(f"{out}: DONE exists, nothing to do"); return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # the node-local snapshot path changes with every job, so it is not part of the run's identity (review finding 7);
    # the weights are identified by FAM's pinned revision and the fetch record's shard SHA-256, kept in run_meta
    cfg = {k: v for k, v in vars(args).items() if k not in ("out", "keep_adapter", "base", "fetch_record")}
    for k in ("episodes", "val_episodes", "eval", "practice"):
        cfg[k + "_sha"] = HR.file_sha(getattr(args, k)) if getattr(args, k) else None
    cfg["git_commit"] = HR.sh(["git", "rev-parse", "HEAD"])
    cfgp = out / "config.json"
    if cfgp.exists() and json.load(open(cfgp)) != cfg:
        sys.exit(f"config in {cfgp} differs from this invocation; refusing to mix runs")
    B2R.write_json(cfg, cfgp, indent=1, sort_keys=True)
    meta = {"argv": sys.argv, "host": platform.node(), "start": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_commit": cfg["git_commit"], "git_dirty": HR.sh(["git", "status", "--porcelain"]) != "",
            "gpu": HR.sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
            "torch": torch.__version__, "python": sys.version, "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "pip_freeze": HR.sh([sys.executable, "-m", "pip", "list", "--format=freeze"]),
            "eval_roles": list(eval_roles), "base_path": args.base,
            "fetch_record": (json.load(open(args.fetch_record)) if args.fetch_record else None)}
    meta["pip_freeze_sha"] = hashlib.sha256(meta["pip_freeze"].encode()).hexdigest()
    try:
        import peft
        import transformers
        meta["transformers"] = transformers.__version__; meta["peft"] = peft.__version__
    except Exception:  # noqa: BLE001
        pass

    t_load = time.time()
    tok, model = HR.load_model(args.base)
    meta["load_sec"] = round(time.time() - t_load, 1)
    evalp = read_jsonl(args.eval) if (args.eval and eval_roles) else []
    practice = read_jsonl(args.practice) if args.practice else []
    if args.base_only:                                 # the untrained model: the 0% point of every arm (no data)
        model.to(device)
        score_all(model, tok, device, out, "final", evalp, practice, eval_roles)
        meta["run_sec"] = round(time.time() - t_start, 1)
        B2R.write_json(meta, out / "run_meta.json", indent=1)
        tmp = out / "DONE.tmp"; tmp.write_text("ok\n"); os.replace(tmp, out / "DONE")
        return
    t_data = time.time()
    eps = EP.read(args.episodes)[: args.n_train]
    veps = EP.read(args.val_episodes)
    if len(eps) < args.n_train:
        sys.exit(f"{args.episodes} has {len(eps)} episodes, fewer than {args.n_train}")
    seqs = D.arm_sequences(eps, args.arm)
    val = D.arm_sequences(veps, args.arm)
    enc_tr = [HR.encode(tok, s.text, s.spans, args.max_len) for s in seqs]
    enc_va = [HR.encode(tok, s.text, s.spans, args.max_len) for s in val]
    full_len = [len(tok(s.text)["input_ids"]) for s in seqs]
    tm = {"n_seq": len(seqs), "tokens": int(sum(len(x[0]) for x in enc_tr)), "max_tokens": max(full_len),
          "n_truncated": int(sum(n > args.max_len for n in full_len)),
          "supervised_weight": float(sum(x[1].sum() for x in enc_tr)),
          "straddle_tokens": int(sum(x[2] for x in enc_tr)),
          "success_rate": float(np.mean([s.meta["success"] for s in seqs])),
          "shown_goal_take_rate": float(np.mean([s.meta["shown_goal_take"] for s in seqs])),
          "data_sha": hashlib.sha256(json.dumps([[s.text, s.spans] for s in seqs]).encode()).hexdigest(),
          "data_sec": round(time.time() - t_data, 1)}
    B2R.write_json(tm, out / "train_meta.json", indent=1)
    from peft import PeftModel
    saved = out / "adapter_final" if (out / "adapter_final" / "adapter_config.json").exists() else None
    if saved is not None:
        model = PeftModel.from_pretrained(model, saved).to(device)
        if not (out / "val.json").exists():
            B2R.write_json({"val_loss_per_token": HR.evaluate_loss(model, tok, enc_va, device, args.micro_bs),
                            "steps": None, "train_sec": None, "recomputed": True}, out / "val.json")
    else:
        for f in list(out.glob("scores_*.jsonl")) + [out / "val.json"]:
            f.unlink(missing_ok=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        keys = [len(D.render(ep, ep["task"], None, None).text) for ep in eps]   # shared by every arm of the seed
        model = train(args, tok, model, enc_tr, enc_va, out, device, len(enc_tr), evalp, practice, eval_roles, keys)
    t_score = time.time()
    score_all(model, tok, device, out, "final", evalp, practice, eval_roles)
    meta["final_score_sec"] = round(time.time() - t_score, 1)
    rows = {}
    for kind, probes, nroles in (("practice", practice, 1), ("eval", evalp, len(eval_roles))):
        p = out / f"scores_final_{kind}.jsonl"
        if probes and nroles:
            rows[kind] = sum(1 for _ in open(p))
            if rows[kind] != len(probes) * nroles:
                sys.exit(f"{p} has {rows[kind]} rows, expected {len(probes) * nroles}")
    if device.type == "cuda":
        meta["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    try:
        v = json.load(open(out / "val.json"))
        if v.get("train_sec") and v.get("steps"):
            meta["sec_per_step"] = round(v["train_sec"] / v["steps"], 4)
    except (OSError, ValueError):
        pass
    meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    meta["run_sec"] = round(time.time() - t_start, 1)     # this process: load, data, training, scoring
    meta["n_score_rows"] = rows
    B2R.write_json(meta, out / "run_meta.json", indent=1)
    if args.keep_adapter:
        if (out / "adapter_final" / "adapter_config.json").exists():
            B2R.keep_bf16(out)
    else:
        shutil.rmtree(out / "adapter_final", ignore_errors=True)
    tmp = out / "DONE.tmp"
    tmp.write_text("ok\n")
    os.replace(tmp, out / "DONE")                     # atomic marker


if __name__ == "__main__":
    main()
