"""W5 GPU runner (design section 7). Two modes.

train    train one new arm (S5, H3, or S as the pipeline check) exactly as B trains (B's encode, collate, loss,
         optimizer, schedule, LoRA config and learning rate 1e-3 from B's gate), then score B's LR9 probe sets
         int, onpol_P, onpol_S (-> scores_final.jsonl) and the W5 deployment sets (-> scores_w5.jsonl).

    python -m wf.research.w5.run train --out DIR --base PATH --gen LR9 --arm S5 --seed 0 \
        --b-probes B_PROBES.jsonl --w5-probes W5_PROBES.jsonl

rescore  for each line "ARM SEED" of a run list, load B's restored adapter_final, check its SHA-256 against the
         archive manifest, rescore B's check probes (compared with B's stored scores) and score the W5 deployment
         sets (-> OUT/<arm>/seed<k>/scores_w5.jsonl, check.json, DONE).

    python -m wf.research.w5.run rescore --out ROOT --base PATH --adapter-root B_RUNS --runlist LIST \
        --w5-probes W5_PROBES.jsonl --check-probes CHECK_PROBES.jsonl --check-expected CHECK_EXPECTED.jsonl \
        --sha-manifest B_adapters_ICE_sha256.txt

Both modes resume: finished units (a run with DONE; a scored probe x role) are skipped.

The single change from B's frozen train() (wf/research/house/run.py) is that the midpoint adapter is not saved (W5
never scores it, and scratch is limited); `train_w5` is otherwise B's code verbatim (tests/research/test_w5.py
checks the diff).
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

from wf.research.house import run as BR
from wf.research.w5 import data as WD
from wf.research.w5.checks import compare_check, complete, load_jsonl, read_sha_manifest

B_SETS_FOR_NEW_ARMS = ("int", "onpol_P", "onpol_S")
SCORE_ARM = "S"          # any untagged B arm: selects B's untagged scoring variant ("none", "explore")
B_LR = 1e-3              # B's gate.json (job 7528510): the learning rate of every B grid run


def train_w5(args, tok, model, train_items, val_items, out: Path, device, n_main: int):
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
            for b in BR.batches(train_items, args.bs, rng):
                yield ep, b
            ep += 1
    for ep, b in stream():
        if step >= total:
            break
        if True:
            ids, att, w = BR.collate(b, tok.pad_token_id, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                num, den = BR.weighted_loss(model, ids, att, w)
            loss = num / den.clamp_min(1e-6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0 or step == total:
                log.write(json.dumps({"step": step, "epoch": ep, "loss": float(loss), "lr": sched.get_last_lr()[0],
                                      "sec": round(time.time() - t0, 1)}) + "\n"); log.flush()
    model.save_pretrained(out / "adapter_final")
    log.close()
    vl = BR.evaluate_loss(model, tok, val_items, device, args.bs)
    json.dump({"val_loss_per_token": vl, "steps": total, "train_sec": round(time.time() - t0, 1)},
              open(out / "val.json", "w"))
    return model


def env_meta() -> dict:
    meta = {"argv": sys.argv, "host": platform.node(), "start": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_commit": BR.sh(["git", "rev-parse", "HEAD"]), "git_dirty": BR.sh(["git", "status", "--porcelain"]) != "",
            "gpu": BR.sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
            "torch": torch.__version__, "python": sys.version, "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "pip_freeze": BR.sh([sys.executable, "-m", "pip", "freeze"])}
    try:
        import peft
        import transformers
        meta["transformers"] = transformers.__version__; meta["peft"] = peft.__version__
    except Exception:  # noqa: BLE001
        pass
    return meta


# ------------------------------------------------------------------------------------------ train mode


def cmd_train(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        print("done already", out); return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {k: v for k, v in vars(a).items() if k not in ("out", "func", "cmd")}
    cfg["b_probes_sha"] = BR.file_sha(a.b_probes); cfg["w5_probes_sha"] = BR.file_sha(a.w5_probes)
    cfg["git_commit"] = BR.sh(["git", "rev-parse", "HEAD"])
    cfgp = out / "config.json"
    if cfgp.exists() and json.load(open(cfgp)) != cfg:
        sys.exit(f"config in {cfgp} differs from this invocation; refusing to mix runs")
    json.dump(cfg, open(cfgp, "w"), indent=1, sort_keys=True)
    meta = env_meta()
    tok, model = BR.load_model(a.base)
    seqs = WD.build_sequences(a.gen, a.arm, a.n_train, a.seed)
    val = WD.build_sequences(a.gen, a.arm, a.n_val, 10_000 + a.seed)
    enc_tr = [BR.encode(tok, s.text, s.spans, a.max_len) for s in seqs]
    enc_va = [BR.encode(tok, s.text, s.spans, a.max_len) for s in val]
    from wf.research.house import data as D
    tm = {"n_seq": len(seqs), "n_main": len(seqs), "n_aux": 0, "tokens": int(sum(len(x[0]) for x in enc_tr)),
          "supervised_weight": float(sum(x[1].sum() for x in enc_tr)), "straddle_tokens": int(sum(x[2] for x in enc_tr)),
          "data_sha": D.sha256_jsonl([[s.text, s.spans] for s in seqs]),
          "informed_share": float(np.mean([c == "informed" for s in seqs for c in s.meta["choosers"]])),
          "policy_counts": {f"{p}:{e}": sum(1 for s in seqs if (s.meta["policy"], s.meta["eps"]) == (p, e))
                            for p, e in sorted({(s.meta["policy"], s.meta["eps"]) for s in seqs})}}
    json.dump(tm, open(out / "train_meta.json", "w"), indent=1)
    from peft import PeftModel
    if not (out / "adapter_final" / "adapter_config.json").exists():
        model = train_w5(a, tok, model, enc_tr, enc_va, out, device, tm["n_main"])
    else:
        model = PeftModel.from_pretrained(model, out / "adapter_final").to(device)
        if not (out / "val.json").exists():
            json.dump({"val_loss_per_token": BR.evaluate_loss(model, tok, enc_va, device, a.bs), "steps": None,
                       "train_sec": None, "recomputed": True}, open(out / "val.json", "w"))
    meta["adapter_sha256"] = BR.file_sha(out / "adapter_final" / "adapter_model.safetensors")
    w5p = [p for p in load_jsonl(a.w5_probes) if p["gen"] == a.gen][: a.max_w5_probes or None]
    BR.score_probes(model, tok, w5p, SCORE_ARM, device, out / "scores_w5.jsonl")
    if not a.no_b_probes:
        bp = [p for p in load_jsonl(a.b_probes) if p["gen"] == a.gen and p["set"] in B_SETS_FOR_NEW_ARMS]
        BR.score_probes(model, tok, bp, SCORE_ARM, device, out / "scores_final.jsonl")
    meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    meta["inputs"] = {"b_probes": cfg["b_probes_sha"], "w5_probes": cfg["w5_probes_sha"], "data_sha": tm["data_sha"]}
    json.dump(meta, open(out / "run_meta.json", "w"), indent=1)
    (out / "DONE").write_text("ok\n")


# ------------------------------------------------------------------------------------------ rescore mode


def cmd_rescore(a):
    from peft import PeftModel
    root = Path(a.out); root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shas = read_sha_manifest(a.sha_manifest) if a.sha_manifest else {}
    w5p = [p for p in load_jsonl(a.w5_probes) if p["gen"] == a.gen][: a.max_w5_probes or None]
    chk = [p for p in load_jsonl(a.check_probes) if p["gen"] == a.gen]
    expected = load_jsonl(a.check_expected)
    tok, base = BR.load_model(a.base)
    base.to(device)
    w5sha = BR.file_sha(a.w5_probes)
    for line in open(a.runlist):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        arm, seed = line.split()[:2]
        out = root / arm / f"seed{seed}"
        if (out / "DONE").exists():
            print("skip", out); continue
        out.mkdir(parents=True, exist_ok=True)
        rel = f"runs/{a.base_dir}/{a.gen}/{arm}/seed{seed}/adapter_final"
        adir = Path(a.adapter_root) / a.base_dir / a.gen / arm / f"seed{seed}" / "adapter_final"
        meta = env_meta()
        meta.update({"arm": arm, "seed": int(seed), "adapter_dir": str(adir), "w5_probes_sha": w5sha})
        sf = adir / "adapter_model.safetensors"
        if not sf.exists():
            meta["error"] = "adapter missing"; json.dump(meta, open(out / "run_meta.json", "w"), indent=1)
            print("MISSING", sf); continue
        got = BR.file_sha(sf)
        want = shas.get(rel + "/adapter_model.safetensors")
        meta["adapter_sha256"] = got; meta["adapter_sha256_expected"] = want
        if shas and got != want:
            meta["error"] = "adapter sha mismatch"; json.dump(meta, open(out / "run_meta.json", "w"), indent=1)
            print("SHA MISMATCH", sf); continue
        t0 = time.time()
        model = PeftModel.from_pretrained(base, adir).to(device)
        BR.score_probes(model, tok, chk, SCORE_ARM, device, out / "scores_check.jsonl")
        exp = [e for e in expected if e["arm"] == arm and int(e["seed"]) == int(seed)]
        cres = compare_check(load_jsonl(out / "scores_check.jsonl"), exp)
        json.dump(cres, open(out / "check.json", "w"), indent=1)
        BR.score_probes(model, tok, w5p, SCORE_ARM, device, out / "scores_w5.jsonl")
        base = model.unload()
        meta["score_sec"] = round(time.time() - t0, 1)
        meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        meta["complete"] = complete(out / "scores_w5.jsonl", w5p)
        json.dump(meta, open(out / "run_meta.json", "w"), indent=1)
        if meta["complete"]:
            (out / "DONE").write_text("ok\n")
        print(f"{arm} seed{seed}: check {cres} complete {meta['complete']} {meta['score_sec']} s", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", required=True); t.add_argument("--base", required=True); t.add_argument("--base-id", default="")
    t.add_argument("--gen", required=True); t.add_argument("--arm", required=True, choices=WD.W5_ARMS)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--b-probes", required=True); t.add_argument("--w5-probes", required=True)
    t.add_argument("--n-train", type=int, default=20000); t.add_argument("--n-val", type=int, default=1000)
    t.add_argument("--epochs", type=int, default=2); t.add_argument("--bs", type=int, default=64)
    t.add_argument("--lr", type=float, default=B_LR); t.add_argument("--lora-r", type=int, default=32)
    t.add_argument("--max-len", type=int, default=512)
    t.add_argument("--max-w5-probes", type=int, default=0, help="smoke only: score the first N W5 probes")
    t.add_argument("--no-b-probes", action="store_true", help="smoke only")
    t.set_defaults(func=cmd_train)
    r = sub.add_parser("rescore")
    r.add_argument("--out", required=True); r.add_argument("--base", required=True)
    r.add_argument("--base-dir", default="OLMo-2-0425-1B"); r.add_argument("--gen", default="LR9")
    r.add_argument("--adapter-root", required=True); r.add_argument("--runlist", required=True)
    r.add_argument("--w5-probes", required=True); r.add_argument("--check-probes", required=True)
    r.add_argument("--check-expected", required=True); r.add_argument("--sha-manifest", default="")
    r.add_argument("--max-w5-probes", type=int, default=0, help="smoke only")
    r.set_defaults(func=cmd_rescore)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
