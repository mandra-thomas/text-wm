"""Train one selective-invariance world model (LoRA) and score the probes (SI design v2, section 11).

Reuses Workstream B's runner unchanged for tokenization with supervised spans, model loading, training (fixed number
of optimizer steps set by the natural trajectories; copy arms draw batches from the larger pool) and validation loss:
`wf.research.house.run.{encode, load_model, train, evaluate_loss, file_sha, sh}`. New here: the SI data
(`wf.research.si.data`), the SI probe scoring (first-token and full-reply readouts on the same forward pass) and the
tokenization check.

    python -m wf.research.si.run --out DIR --base MODEL_PATH --arm SEL --seed 0 --probes PROBES.jsonl --lr 3e-4

Resume: each stage is skipped when its output exists (adapter_final -> training done; scores rows already written ->
not rescored; DONE -> the whole run is done). A config mismatch with an existing run directory is refused.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np


def _done_keys(path: Path) -> set:
    done = set()
    if path.exists():
        raw = path.read_bytes()
        if raw and not raw.endswith(b"\n"):                 # a torn last line from a killed job
            path.write_bytes(raw[: raw.rfind(b"\n") + 1])
        for line in open(path):
            try:
                r = json.loads(line)
                done.add((r["probe_id"], r["line"]))
            except Exception:  # noqa: BLE001
                pass
    return done


RESUME_IGNORED = ("git_commit",)


def same_config(old: dict, new: dict) -> bool:
    """Equality of run configs for resuming, ignoring the commit (confirming review m5: the freeze guard allows
    notes-only commits after the tag, which must not make a partly finished run unresumable; the commit of every
    invocation is still recorded in run_meta.json)."""
    strip = lambda d: {k: v for k, v in d.items() if k not in RESUME_IGNORED}
    return strip(old) == strip(new)


def score_probes(model, tok, probes, seed, device, out_path: Path, bs: int = 32):
    import torch
    from wf.research.si import data as D
    model.eval()
    jobs = D.scoring_jobs(probes, seed, _done_keys(out_path))
    f = open(out_path, "a")
    with torch.no_grad():
        for i in range(0, len(jobs), bs):
            chunk = jobs[i:i + bs]
            seqs, cuts = [], []
            for (_, _, _, prefix, succ, fail) in chunk:
                for cand in (succ, fail):
                    enc = tok(prefix + cand, return_offsets_mapping=True, add_special_tokens=True)
                    first = next(j for j, (s, e) in enumerate(enc["offset_mapping"]) if e > s and s >= len(prefix))
                    strad = any(s < len(prefix) < e for (s, e) in enc["offset_mapping"])
                    seqs.append(enc["input_ids"]); cuts.append((first, strad))
            L = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros_like(ids)
            for k, s in enumerate(seqs):
                ids[k, : len(s)] = torch.tensor(s); att[k, : len(s)] = 1
            ids, att = ids.to(device), att.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(input_ids=ids, attention_mask=att).logits
            lp = torch.log_softmax(logits.float(), dim=-1)
            for c, (pid, pset, lk, prefix, succ, fail) in enumerate(chunk):
                vals = []
                for k in (2 * c, 2 * c + 1):
                    first, strad = cuts[k]
                    n = len(seqs[k])
                    tgt = ids[k, first:n]
                    tok_lp = lp[k, first - 1:n - 1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                    vals.append((float(tok_lp.sum()), float(tok_lp[0]), strad, int(tgt[0])))
                (ls, l1s, st_s, t_s), (lf, l1f, st_f, t_f) = vals
                row = {"probe_id": pid, "set": pset, "line": lk, "logp_succ": ls, "logp_fail": lf, "L_full": ls - lf,
                       "first_succ": l1s, "first_fail": l1f, "L_first": l1s - l1f if t_s != t_f else None,
                       "mass_first": math.exp(l1s) + math.exp(l1f), "mass_full": math.exp(ls) + math.exp(lf),
                       "straddle": bool(st_s or st_f)}
                f.write(json.dumps(row) + "\n")
            f.flush()
    f.close()


def main(argv=None):
    import torch
    from wf.research.house import run as B
    from wf.research.si import data as D
    from wf.research.si import tokcheck
    from wf.research.si import world as W
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", required=True, help="local model snapshot path")
    ap.add_argument("--base-id", default="")
    ap.add_argument("--env", default="E1", choices=["E1", "E2"])
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--tokcheck", action="store_true", help="write tokcheck.json (smoke)")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"],
                    help="model dtype; float32 only for CPU dry runs (bf16 matmuls are emulated, single-threaded and "
                         "very slow on CPUs without native bf16, found in the ICE CPU dry run, job 7655324)")
    args = ap.parse_args(argv)
    env = {"E1": W.E1, "E2": W.E2}[args.env]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        print("done already:", out); return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {k: v for k, v in vars(args).items() if k not in ("out", "no_score", "tokcheck")}
    cfg["probes_sha"] = B.file_sha(args.probes)
    cfg["git_commit"] = B.sh(["git", "rev-parse", "HEAD"])
    cfgp = out / "config.json"
    if cfgp.exists() and not same_config(json.load(open(cfgp)), cfg):
        sys.exit(f"config in {cfgp} differs from this invocation; refusing to mix runs")
    if not cfgp.exists():
        json.dump(cfg, open(cfgp, "w"), indent=1, sort_keys=True)
    else:                                   # keep the original; record the resuming commit in run_meta
        pass
    meta = {"argv": sys.argv, "host": platform.node(), "start": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_commit": cfg["git_commit"], "git_dirty": B.sh(["git", "status", "--porcelain"]) != "",
            "gpu": B.sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
            "torch": torch.__version__, "python": sys.version, "slurm_job": os.environ.get("SLURM_JOB_ID")}
    t_start = time.time()
    tok, model = B.load_model(args.base, dtype=getattr(torch, args.dtype))
    if args.tokcheck:
        json.dump(tokcheck.run_all(tok), open(out / "tokcheck.json", "w"), indent=1)
    seqs = D.build_sequences(env, args.arm, args.n_train, args.seed)
    val = D.build_sequences(env, "N", args.n_val, 10_000 + args.seed)     # natural validation for every arm
    enc_tr = [B.encode(tok, s.text, s.spans, args.max_len) for s in seqs]
    enc_va = [B.encode(tok, s.text, s.spans, args.max_len) for s in val]
    n_main = sum(1 for s in seqs if "aux" not in s.meta)
    tm = {"n_seq": len(seqs), "n_main": n_main, "n_copies": len(seqs) - n_main,
          "tokens": int(sum(len(x[0]) for x in enc_tr)),
          "tokens_natural": int(sum(len(x[0]) for x, s in zip(enc_tr, seqs) if "aux" not in s.meta)),
          "supervised_weight": float(sum(x[1].sum() for x in enc_tr)),
          "straddle_tokens": int(sum(x[2] for x in enc_tr)), "data_sha": D.sha256_seqs(seqs),
          "plan": D.plan_summary(env, args.arm, args.n_train, args.seed)}
    json.dump(tm, open(out / "train_meta.json", "w"), indent=1)
    from peft import PeftModel
    if not (out / "adapter_final" / "adapter_config.json").exists():
        model = B.train(args, tok, model, enc_tr, enc_va, out, device, n_main)
    else:
        model = PeftModel.from_pretrained(model, out / "adapter_final").to(device)
        if not (out / "val.json").exists():
            json.dump({"val_loss_per_token": B.evaluate_loss(model, tok, enc_va, device, args.bs), "steps": None,
                       "train_sec": None, "recomputed": True}, open(out / "val.json", "w"))
    if not args.no_score:
        probes = [json.loads(l) for l in open(args.probes)]
        probes = [p for p in probes if p["env"] == args.env]
        score_probes(model, tok, probes, args.seed, device, out / "scores_final.jsonl")
    meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    meta["wall_sec"] = round(time.time() - t_start, 1)
    meta["inputs"] = {"probes": cfg["probes_sha"], "data_sha": tm["data_sha"]}
    json.dump(meta, open(out / "run_meta.json", "w"), indent=1)
    (out / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
