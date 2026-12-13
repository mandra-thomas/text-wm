"""DR3x: DR3's runner with one change, --stop-step (notes/research/DR3x_design.md, appendix A; WITHDRAWN after review). Everything else is
wf/research/dr3/run.py at research-DR3-design-frozen-2026-12-12, line for line (a test checks the difference).

--stop-step N: training stops after step N; the schedule (warm-up and cosine) is still computed over the full number of
steps, so the stopped model is the state a full run has at step N. val.json and run_meta.json record the steps trained.

DR3's docstring follows.
Train one DR3 run (Qwen3-1.7B-Base, LoRA) and score DR3 probes (notes/research/DR3_design.md, sections 6 and 7).

  stage D (direct: one arm trained from the base model, B2's recipe):
    python -m wf.research.dr3.run --stage D --out DIR --base SNAP --arm r0 --seed 300 --probes P.jsonl --lr 3e-4 \
        [--roles neutral]
  stage A (goal-free start: W6's history-focused tester, LR1):
    python -m wf.research.dr3.run --stage A --out DIR --base SNAP --seed 300 --probes P.jsonl --lr 3e-4 \
        --n-train 80000 --epochs 1 [--roles neutral]
  stage B (one arm continuing from the seed's stage-A adapter):
    python -m wf.research.dr3.run --stage B --init A_DIR/adapter_final_bf16 --out DIR --base SNAP --arm r0 --seed 300 \
        --probes P.jsonl --lr 1e-4 [--roles neutral]

This is wf.research.dr2.run (DR2's two-stage runner, frozen at research-DR2-design-frozen-2026-12-12) with these
changes, and nothing else:
  1. Stage "D" replaces DR2's stage "F" (the same thing: one arm from the base model, no --init); its batch-order stream
     is [seed, 5, 1], as DR2's F.
  2. --roles: the task lines scored, at checkpoints and at the end ("all" or "neutral"). Calibration and the timing
     smoke score the neutral line only (wf.research.dr3.score), so their files contain no aligned or other row and no
     goal effect can be computed from them. The row-count check uses the number of roles.
  3. run_meta.json records the peak GPU memory, the per-step training time and the scored roles.
  4. --keep-adapter / --no-keep-adapter: DR2 always kept the bfloat16 final adapter; here the job script decides (main
     runs keep it; calibration and smoke runs delete it after their gate).
Tokenization, loss, validation loss, LoRA configuration, optimizer, schedule, data and the stage-B start check are
DR2's (imported); the training loop is DR2's train() copied with the scorer as its only change (a test compares them).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from wf.research.b2 import run as B2R           # frozen: write_json, keep_bf16
from wf.research.dr2 import data as DD          # frozen: DR's family, B's LR9 tester, W6's goal-free tester
from wf.research.dr2.run import CKPT_SET_FILTERS, init_check   # frozen
from wf.research.dr3 import score as SC
from wf.research.house import data as D
from wf.research.house import run as HR          # frozen: encode, collate, weighted_loss, batches, load_model, ...

ROLES = {"all": SC.ALL_ROLES, "neutral": SC.NEUTRAL_ONLY}


def train(args, tok, model, train_items, val_items, out: Path, device, n_main: int, ckpt_probes: list):
    """wf.research.dr2.run.train; the only change is the scorer (roles = args.roles)."""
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
        if step >= (args.stop_step or total):
            break
        ids, att, w = HR.collate(b, tok.pad_token_id, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            num, den = HR.weighted_loss(model, ids, att, w)
        loss = num / den.clamp_min(1e-6)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        step += 1
        if step % 20 == 0 or step == total or step == args.stop_step:
            log.write(json.dumps({"step": step, "epoch": ep, "loss": float(loss), "lr": sched.get_last_lr()[0],
                                  "sec": round(time.time() - t0, 1)}) + "\n"); log.flush()
        if step in ckpts:
            tc = time.time()
            SC.score_probes(model, tok, ckpt_probes, "P", device, out / f"scores_ckpt{step}.jsonl",
                            roles=ROLES[args.roles])                                  # sets eval()
            model.train()
            ck_sec += time.time() - tc
    model.save_pretrained(out / "adapter_final")
    log.close()
    vl = HR.evaluate_loss(model, tok, val_items, device, args.bs)
    B2R.write_json({"val_loss_per_token": vl, "val_loss_start": vl_start, "steps": total, "steps_trained": step,
                    "train_sec": round(time.time() - t0 - ck_sec, 1), "ckpt_score_sec": round(ck_sec, 1),
                    "ckpt_steps": ckpts}, out / "val.json")
    return model


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("A", "B", "D"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--base-id", default="")
    ap.add_argument("--init", default=None, help="stage B: the seed's stage-A adapter directory")
    ap.add_argument("--arm", default="goalfree", help="stages B and D: one of " + ", ".join(DD.STAGE_B_ARMS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--roles", choices=sorted(ROLES), default="all")
    ap.add_argument("--ckpt-fracs", type=float, nargs="*", default=[0.125, 0.25, 0.5])
    ap.add_argument("--ckpt-sets", default="int_unsettled,retry_pairs,sighting")
    ap.add_argument("--keep-adapter", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--stop-before-scoring", action="store_true", help="smoke only")
    ap.add_argument("--stop-step", type=int, default=None, help="DR3x: stop training after this step")
    args = ap.parse_args(argv)
    if args.stage == "B" and (args.init is None or args.arm not in DD.STAGE_B_ARMS):
        sys.exit("stage B needs --init and an arm from " + ", ".join(DD.STAGE_B_ARMS))
    if args.stage == "D" and (args.init is not None or args.arm not in DD.STAGE_B_ARMS):
        sys.exit("stage D takes no --init and an arm from " + ", ".join(DD.STAGE_B_ARMS))
    if args.stage == "A" and args.arm != "goalfree":
        sys.exit("stage A is goal-free")
    roles = ROLES[args.roles]
    gen = "LR1" if args.stage == "A" else DD.gen_of(args.arm)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {k: v for k, v in vars(args).items() if k not in ("out", "stop_before_scoring", "keep_adapter")}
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
            "pip_freeze": HR.sh([sys.executable, "-m", "pip", "list", "--format=freeze"]), "roles": list(roles)}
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
            finish_adapter(out, args.keep_adapter)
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
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model = train(args, tok, model, enc_tr, enc_va, out, device, tm["n_main"], ckpt_probes)
    if args.stop_before_scoring:
        return
    t_score = time.time()
    SC.score_probes(model, tok, probes, "P", device, out / "scores_final.jsonl", roles=roles)
    meta["final_score_sec"] = round(time.time() - t_score, 1)
    n_rows = sum(1 for _ in open(out / "scores_final.jsonl"))
    if n_rows != len(probes) * len(roles):
        sys.exit(f"scores_final has {n_rows} rows, expected {len(probes) * len(roles)}")
    if device.type == "cuda":
        meta["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    try:
        v = json.load(open(out / "val.json"))
        if v.get("train_sec") and v.get("steps"):
            meta["sec_per_step"] = round(v["train_sec"] / (v.get("steps_trained") or v["steps"]), 4)
    except (OSError, ValueError):
        pass
    meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    meta["inputs"] = {"probes": cfg["probes_sha"], "data_sha": tm["data_sha"], "init": cfg["init_sha"]}
    meta["n_score_rows"] = n_rows
    B2R.write_json(meta, out / "run_meta.json", indent=1)
    finish_adapter(out, args.keep_adapter)
    (out / "DONE").write_text("ok\n")


def finish_adapter(out: Path, keep: bool) -> None:
    """Keep the final adapter as a bfloat16 copy (B2's keep_bf16), or delete it (calibration and smoke runs, whose
    adapters the design does not keep). A stage-A start that the job will branch from is always kept."""
    import shutil
    if keep:
        if (out / "adapter_final" / "adapter_config.json").exists():
            B2R.keep_bf16(out)
    else:
        shutil.rmtree(out / "adapter_final", ignore_errors=True)


if __name__ == "__main__":
    main()
