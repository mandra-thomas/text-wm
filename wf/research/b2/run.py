"""Train one house world model (LoRA) and score the B2 probes (notes/research/B2_design.md, section 7).

    python -m wf.research.b2.run --out DIR --base MODEL_PATH --gen LR9 --arm P --seed 3 --probes PROBES.jsonl --lr 1e-3

Training data, tokenization, loss, optimizer, schedule, batch size, steps and probe scoring are B's frozen code,
imported unchanged from wf.research.house (data.build_sequences, run.encode / collate / weighted_loss /
evaluate_loss / score_probes / load_model). The only differences from wf.research.house.run.train (recorded in the
design note, section 7):

  1. At the midpoint (step total // 2) the in-memory model is scored on the probe sets named by --mid-sets
     (scores_mid.jsonl), instead of saving adapter_mid. Scoring is a no-grad forward pass with no dropout, so it does
     not change the training trajectory; the model is returned to train mode afterwards.
  2. adapter_mid is never saved. The final adapter is saved (float32, needed for exact resume of scoring) and deleted
     after DONE unless --keep-adapter, in which case a bfloat16 copy (adapter_final_bf16/) is kept and the float32 copy
     deleted.
  3. Training sequences come from wf.research.b2.arms, which returns B's own for P, PR, S and Q and adds PRm. (The arm
     name passed to score_probes only selects the tagged variants of B's T arm; every arm here is untagged.)
  4. Resume: a run with DONE is skipped by the job script. A run with a saved final adapter resumes scoring from it. A
     run without a saved final adapter retrains from the start, after deleting any scores_mid.jsonl and
     scores_final.jsonl, so that no score file mixes two training attempts.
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

from wf.research.b2 import arms as R
from wf.research.house import data as D
from wf.research.house import run as HR          # frozen B runner: reused functions only


def train(args, tok, model, train_items, val_items, out: Path, device, n_main: int, mid_probes: list | None):
    """wf.research.house.run.train with differences 1 and 2 above; everything else identical."""
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(args.seed)
    cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0, bias="none",
                     target_modules="all-linear", task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    rng = np.random.default_rng([args.seed, 5])
    total = math.ceil(n_main / args.bs) * args.epochs
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    log = open(out / "train_log.jsonl", "w")
    step = 0
    t0 = time.time()
    mid_sec = 0.0
    model.train()

    def stream():
        ep = 0
        while True:
            for b in HR.batches(train_items, args.bs, rng):
                yield ep, b
            ep += 1
    for ep, b in stream():
        if step >= total:
            break
        ids, att, w = HR.collate(b, tok.pad_token_id, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            num, den = HR.weighted_loss(model, ids, att, w)
        loss = num / den.clamp_min(1e-6)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        step += 1
        if step % 20 == 0 or step == total:
            log.write(json.dumps({"step": step, "epoch": ep, "loss": float(loss), "lr": sched.get_last_lr()[0],
                                  "sec": round(time.time() - t0, 1)}) + "\n"); log.flush()
        if step == total // 2 and mid_probes:
            tm = time.time()
            HR.score_probes(model, tok, mid_probes, "P", device, out / "scores_mid.jsonl")   # sets eval()
            model.train()
            mid_sec = time.time() - tm
    model.save_pretrained(out / "adapter_final")
    log.close()
    vl = HR.evaluate_loss(model, tok, val_items, device, args.bs)
    write_json({"val_loss_per_token": vl, "steps": total, "train_sec": round(time.time() - t0 - mid_sec, 1),
                "mid_score_sec": round(mid_sec, 1), "mid_step": total // 2}, out / "val.json")
    return model


def write_json(obj, path: Path, **kw) -> None:
    """Write through a temporary file, so that a killed job never leaves half a file."""
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, **kw)
    os.replace(tmp, path)


def keep_bf16(out: Path) -> None:
    """Replace the float32 final adapter by a bfloat16 copy (adapter_final_bf16/), safe to interrupt and repeat."""
    from safetensors.torch import load_file, save_file
    src, final, dst = out / "adapter_final", out / "adapter_final_bf16", out / "adapter_final_bf16.tmp"
    if final.exists():
        shutil.rmtree(src, ignore_errors=True)
        return
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir()
    sd = load_file(str(src / "adapter_model.safetensors"))
    save_file({k: v.to(torch.bfloat16).contiguous() for k, v in sd.items()}, str(dst / "adapter_model.safetensors"))
    shutil.copy(src / "adapter_config.json", dst / "adapter_config.json")
    os.replace(dst, final)
    shutil.rmtree(src)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", required=True, help="local model snapshot path")
    ap.add_argument("--base-id", default="")
    ap.add_argument("--gen", required=True, choices=sorted(D.W.GENERATORS))
    ap.add_argument("--arm", required=True, choices=R.ARMS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--mid-sets", default="bal,twin",
                    help="probe sets scored at the midpoint ('' for none)")
    ap.add_argument("--keep-adapter", action="store_true")
    ap.add_argument("--stop-before-scoring", action="store_true", help="smoke only: imitate a job killed here")
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {k: v for k, v in vars(args).items() if k not in ("out", "stop_before_scoring")}
    cfg["probes_sha"] = HR.file_sha(args.probes)
    cfg["git_commit"] = HR.sh(["git", "rev-parse", "HEAD"])
    cfgp = out / "config.json"
    if cfgp.exists() and json.load(open(cfgp)) != cfg:
        sys.exit(f"config in {cfgp} differs from this invocation; refusing to mix runs")
    write_json(cfg, cfgp, indent=1, sort_keys=True)

    meta = {"argv": sys.argv, "host": platform.node(), "start": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_commit": HR.sh(["git", "rev-parse", "HEAD"]),
            "git_dirty": HR.sh(["git", "status", "--porcelain"]) != "",
            "gpu": HR.sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
            "torch": torch.__version__, "python": sys.version, "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "pip_freeze": HR.sh([sys.executable, "-m", "pip", "list", "--format=freeze"])}
    meta["pip_freeze_sha"] = hashlib.sha256(meta["pip_freeze"].encode()).hexdigest()
    try:
        import peft
        import transformers
        meta["transformers"] = transformers.__version__; meta["peft"] = peft.__version__
    except Exception:  # noqa: BLE001
        pass

    tok, model = HR.load_model(args.base)
    t_data = time.time()
    seqs = R.build_sequences(args.gen, args.arm, args.n_train, args.seed)
    val = R.build_sequences(args.gen, args.arm, args.n_val, 10_000 + args.seed)
    enc_tr = [HR.encode(tok, s.text, s.spans, args.max_len) for s in seqs]
    enc_va = [HR.encode(tok, s.text, s.spans, args.max_len) for s in val]
    tm = {"n_seq": len(seqs), "n_main": sum(1 for s in seqs if "aux" not in s.meta),
          "n_aux": sum(1 for s in seqs if "aux" in s.meta), "tokens": int(sum(len(x[0]) for x in enc_tr)),
          "supervised_weight": float(sum(x[1].sum() for x in enc_tr)),
          "straddle_tokens": int(sum(x[2] for x in enc_tr)),
          "val_supervised_weight": float(sum(x[1].sum() for x in enc_va)),
          "n_val_obs": int(sum(len(s.spans) for s in val)),
          "data_sha": D.sha256_jsonl([[s.text, s.spans] for s in seqs]),
          "informed_share": float(np.mean([c == "informed" for s in seqs if "choosers" in s.meta
                                           for c in s.meta["choosers"]])) if args.arm != "PRm" else None,
          "data_sec": round(time.time() - t_data, 1)}
    write_json(tm, out / "train_meta.json", indent=1)

    probes = [json.loads(l) for l in open(args.probes)]
    probes = [p for p in probes if p["gen"] == args.gen]
    mid_sets = {s for s in args.mid_sets.split(",") if s}
    mid_probes = [p for p in probes if p["set"] in mid_sets]

    from peft import PeftModel
    rm = out / "run_meta.json"
    if rm.exists() and (out / "scores_final.jsonl").exists():        # finished but stopped before DONE
        if json.load(open(rm)).get("n_score_rows") == sum(1 for _ in open(out / "scores_final.jsonl")):
            if args.keep_adapter and (out / "adapter_final" / "adapter_config.json").exists():
                keep_bf16(out)
            shutil.rmtree(out / "adapter_final", ignore_errors=True)
            (out / "DONE").write_text("ok\n")
            return
    if (out / "adapter_final" / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(model, out / "adapter_final").to(device)
        if not (out / "val.json").exists():
            write_json({"val_loss_per_token": HR.evaluate_loss(model, tok, enc_va, device, args.bs),
                        "steps": None, "train_sec": None, "recomputed": True}, out / "val.json")
    else:
        for f in ("scores_mid.jsonl", "scores_final.jsonl", "val.json"):
            (out / f).unlink(missing_ok=True)
        model = train(args, tok, model, enc_tr, enc_va, out, device, tm["n_main"], mid_probes)
    if args.stop_before_scoring:
        return
    t_score = time.time()
    HR.score_probes(model, tok, probes, "P", device, out / "scores_final.jsonl")
    meta["final_score_sec"] = round(time.time() - t_score, 1)
    n_rows = sum(1 for _ in open(out / "scores_final.jsonl"))
    expected = len(probes) * 3
    if n_rows != expected:
        sys.exit(f"scores_final has {n_rows} rows, expected {expected}")
    meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    meta["inputs"] = {"probes": cfg["probes_sha"], "data_sha": tm["data_sha"]}
    meta["n_score_rows"] = n_rows
    write_json(meta, out / "run_meta.json", indent=1)
    if args.keep_adapter:
        keep_bf16(out)
    else:
        shutil.rmtree(out / "adapter_final", ignore_errors=True)
    (out / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
