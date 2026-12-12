"""Train one DR2 stage (OLMo 2 1B, LoRA) and score the DR2 probes (notes/research/DR2_design.md, section 6).

  stage A (shared goal-free start):
    python -m wf.research.dr2.run --stage A --out DIR --base MODEL --seed 100 --probes P.jsonl --lr 1e-3 --n-train 80000 --epochs 1
  stage B (one coupling arm, continuing from the seed's stage-A adapter):
    python -m wf.research.dr2.run --stage B --init A_DIR/adapter_final_bf16 --out DIR --base MODEL --arm rp1 --seed 100 \
        --probes P.jsonl --lr 1e-3
  stage F (the from-base anchor: one coupling arm trained from the base model with B2's recipe, no shared start):
    python -m wf.research.dr2.run --stage F --out DIR --base MODEL --arm rp1 --seed 100 --probes P.jsonl --lr 1e-3

The training loop is wf.research.b2.run.train (B2's, frozen) copied here with these changes, and nothing else:
  1. It receives a model that may already carry a LoRA adapter (stage B continues the stage-A adapter, trainable, with
     a fresh AdamW optimizer and B2's schedule); stage A creates the adapter exactly as B2 does (rank 32, alpha 64, no
     dropout, every linear layer).
  2. The in-memory model is scored at several fractions of training (--ckpt-fracs) on a subset of probes
     (--ckpt-sets), each written to scores_ckpt<step>.jsonl, instead of B2's single midpoint file. Scoring is a no-grad
     forward pass in eval mode; the model returns to train mode afterwards, so the training trajectory is unchanged.
  3. The final adapter is always kept, as a bfloat16 copy (adapter_final_bf16/; B2's keep_bf16); the float32 copy is
     deleted once the scores are complete, just before DONE is written.
  4. The batch-order random stream is [seed, 5, stage] (stage 0 for A, 1 for B and F) instead of [seed, 5], so that a
     seed's stage A and stage B draw different orders.
  5. Stage B casts the loaded trainable LoRA parameters to float32 if PEFT loaded them in another dtype (exact for
     bfloat16 values), then checks that every trainable parameter is float32, requires a gradient and equals the
     stage-A file's tensor cast to float32 (train_meta.json "init_check"; a failure stops the run), and records the
     validation loss of the loaded start ("val_loss_start" in val.json).
Tokenization, loss, validation loss and probe scoring are B's (wf.research.house.run). Resume as B2: a run with DONE is
skipped by the job script; a run with a saved float32 final adapter resumes scoring from it; a run without one retrains
from the start after deleting partial score files.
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

from wf.research.b2 import run as B2R           # frozen: write_json, keep_bf16
from wf.research.dr2 import data as DD
from wf.research.house import data as D
from wf.research.house import run as HR          # frozen: encode, collate, weighted_loss, batches, score_probes, ...

CKPT_SET_FILTERS = {
    "int_unsettled": lambda r: r["set"] == "int" and not r["determined"],
    "retry_pairs": lambda r: r["set"] in ("bal", "twin") and r.get("b2_type") == "retry",
    "sighting": lambda r: r["set"] == "int" and not r["determined"] and r["cues"]["neutral"]["ref"]["int"] >= 0.7,
}


def init_check(model, init_dir: str) -> dict:
    """Change 5: the loaded start must be float32, trainable, and equal to the stage-A file cast to float32."""
    from safetensors.torch import load_file
    ref = load_file(str(Path(init_dir) / "adapter_model.safetensors"))
    train_params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    loaded_dtypes = sorted({str(p.dtype) for p in train_params.values()})
    for p in train_params.values():                  # exact: bfloat16 values are representable in float32
        if p.dtype != torch.float32:
            p.data = p.data.float()
    dtypes = sorted({str(p.dtype) for p in train_params.values()})
    matched, max_diff = 0, 0.0
    for n, p in train_params.items():
        key = n.replace(".default", "")
        if key in ref:
            matched += 1
            max_diff = max(max_diff, float((p.detach().float().cpu() - ref[key].float()).abs().max()))
    out = {"n_trainable": len(train_params), "n_matched_to_file": matched, "n_file": len(ref),
           "loaded_dtypes": loaded_dtypes, "trainable_dtypes": dtypes, "max_abs_diff": max_diff}
    out["ok"] = bool(dtypes == ["torch.float32"] and matched == len(ref) == len(train_params) and max_diff == 0.0)
    return out


def train(args, tok, model, train_items, val_items, out: Path, device, n_main: int, ckpt_probes: list):
    """wf.research.b2.run.train with changes 1, 2 and 4 of the module docstring."""
    from peft import LoraConfig, PeftModel, get_peft_model
    torch.manual_seed(args.seed)
    if not isinstance(model, PeftModel):
        cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0, bias="none",
                         target_modules="all-linear", task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
    model.to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    rng = np.random.default_rng([args.seed, 5, 0 if args.stage == "A" else 1])
    vl_start = HR.evaluate_loss(model, tok, val_items, device, args.bs) if args.stage == "B" else None
    total = math.ceil(n_main / args.bs) * args.epochs
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    ckpts = sorted({max(1, int(round(f * total))) for f in args.ckpt_fracs}) if ckpt_probes else []
    log = open(out / "train_log.jsonl", "w")
    step, t0, ck_sec = 0, time.time(), 0.0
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
        if step in ckpts:
            tc = time.time()
            HR.score_probes(model, tok, ckpt_probes, "P", device, out / f"scores_ckpt{step}.jsonl")   # sets eval()
            model.train()
            ck_sec += time.time() - tc
    model.save_pretrained(out / "adapter_final")
    log.close()
    vl = HR.evaluate_loss(model, tok, val_items, device, args.bs)
    B2R.write_json({"val_loss_per_token": vl, "val_loss_start": vl_start, "steps": total,
                    "train_sec": round(time.time() - t0 - ck_sec, 1), "ckpt_score_sec": round(ck_sec, 1),
                    "ckpt_steps": ckpts}, out / "val.json")
    return model


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("A", "B", "F"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--base-id", default="")
    ap.add_argument("--init", default=None, help="stage B: the seed's stage-A adapter directory")
    ap.add_argument("--arm", default="goalfree", help="stage B: one of " + ", ".join(DD.STAGE_B_ARMS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--ckpt-fracs", type=float, nargs="*", default=[0.125, 0.25, 0.5])
    ap.add_argument("--ckpt-sets", default="int_unsettled,retry_pairs,sighting")
    ap.add_argument("--stop-before-scoring", action="store_true", help="smoke only")
    args = ap.parse_args(argv)
    if args.stage == "B" and (args.init is None or args.arm not in DD.STAGE_B_ARMS):
        sys.exit("stage B needs --init and an arm from " + ", ".join(DD.STAGE_B_ARMS))
    if args.stage == "F" and (args.init is not None or args.arm not in DD.STAGE_B_ARMS):
        sys.exit("stage F takes no --init and an arm from " + ", ".join(DD.STAGE_B_ARMS))
    gen = "LR1" if args.stage == "A" else DD.gen_of(args.arm)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {k: v for k, v in vars(args).items() if k not in ("out", "stop_before_scoring")}
    cfg["gen"] = gen
    cfg["probes_sha"] = HR.file_sha(args.probes)
    cfg["init_sha"] = (HR.file_sha(Path(args.init) / "adapter_model.safetensors") if args.init else None)
    cfg["git_commit"] = HR.sh(["git", "rev-parse", "HEAD"])
    cfgp = out / "config.json"
    if cfgp.exists() and json.load(open(cfgp)) != cfg:
        sys.exit(f"config in {cfgp} differs from this invocation; refusing to mix runs")
    B2R.write_json(cfg, cfgp, indent=1, sort_keys=True)
    meta = {"argv": sys.argv, "host": platform.node(), "start": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_commit": cfg["git_commit"], "git_dirty": HR.sh(["git", "status", "--porcelain"]) != "",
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
    if args.stage == "A":
        seqs = DD.stage_a_sequences(args.n_train, args.seed)
        val = DD.stage_a_sequences(args.n_val, 10_000 + args.seed)
    else:
        seqs = DD.stage_b_sequences(args.arm, args.n_train, args.seed)
        val = DD.stage_b_sequences(args.arm, args.n_val, 10_000 + args.seed)
    enc_tr = [HR.encode(tok, s.text, s.spans, args.max_len) for s in seqs]
    enc_va = [HR.encode(tok, s.text, s.spans, args.max_len) for s in val]
    tm = {"n_seq": len(seqs), "n_main": len(seqs), "tokens": int(sum(len(x[0]) for x in enc_tr)),
          "supervised_weight": float(sum(x[1].sum() for x in enc_tr)),
          "straddle_tokens": int(sum(x[2] for x in enc_tr)),
          "data_sha": D.sha256_jsonl([[s.text, s.spans] for s in seqs]), "data_sec": round(time.time() - t_data, 1)}
    B2R.write_json(tm, out / "train_meta.json", indent=1)

    probes = [json.loads(l) for l in open(args.probes)]
    probes = [p for p in probes if p["gen"] == gen]
    names = [s for s in args.ckpt_sets.split(",") if s]
    ckpt_probes = [p for p in probes if any(CKPT_SET_FILTERS[s](p) for s in names)]

    from peft import PeftModel
    rm = out / "run_meta.json"
    if rm.exists() and (out / "scores_final.jsonl").exists():        # finished but stopped before DONE
        if json.load(open(rm)).get("n_score_rows") == sum(1 for _ in open(out / "scores_final.jsonl")):
            if (out / "adapter_final" / "adapter_config.json").exists():
                B2R.keep_bf16(out)
            (out / "DONE").write_text("ok\n")
            return
    saved = out / "adapter_final" if (out / "adapter_final" / "adapter_config.json").exists() else None
    if saved is not None:
        model = PeftModel.from_pretrained(model, saved).to(device)
        if not (out / "val.json").exists():
            B2R.write_json({"val_loss_per_token": HR.evaluate_loss(model, tok, enc_va, device, args.bs),
                            "steps": None, "train_sec": None, "recomputed": True}, out / "val.json")
    else:
        for f in list(out.glob("scores_*.jsonl")) + [out / "val.json"]:
            f.unlink(missing_ok=True)
        if args.stage == "B":
            model = PeftModel.from_pretrained(model, args.init, is_trainable=True)
            tm["init_check"] = init_check(model, args.init)
            B2R.write_json(tm, out / "train_meta.json", indent=1)
            if not tm["init_check"]["ok"]:
                sys.exit(f"the loaded start is not the stage-A adapter in float32: {tm['init_check']}")
        model = train(args, tok, model, enc_tr, enc_va, out, device, tm["n_main"], ckpt_probes)
    if args.stop_before_scoring:
        return
    t_score = time.time()
    HR.score_probes(model, tok, probes, "P", device, out / "scores_final.jsonl")
    meta["final_score_sec"] = round(time.time() - t_score, 1)
    n_rows = sum(1 for _ in open(out / "scores_final.jsonl"))
    if n_rows != len(probes) * 3:
        sys.exit(f"scores_final has {n_rows} rows, expected {len(probes) * 3}")
    meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    meta["inputs"] = {"probes": cfg["probes_sha"], "data_sha": tm["data_sha"], "init": cfg["init_sha"]}
    meta["n_score_rows"] = n_rows
    B2R.write_json(meta, out / "run_meta.json", indent=1)
    if (out / "adapter_final" / "adapter_config.json").exists():
        B2R.keep_bf16(out)
    (out / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
