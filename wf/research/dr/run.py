"""Train one DR house world model (OLMo 2 1B, LoRA) and score B2's probes (notes/research/DR_design.md, section 6).

    python -m wf.research.dr.run --out DIR --base MODEL_PATH --arm rp1 --seed 0 --probes PROBES.jsonl --lr 1e-3

B2's recipe and code, unchanged: the training loop is wf.research.b2.run.train (LoRA r 32 on every linear layer, AdamW,
cosine schedule with 3% warm-up, batch 64, 2 epochs over 20,000 episodes, gradient clip 1, bfloat16 autocast; the in-
memory model is scored at the midpoint on the probe sets named by --mid-sets), tokenization, loss, validation loss
and probe scoring are wf.research.house.run's. Only the training sequences differ: they come from
wf.research.dr.family.build_sequences (generator LR1). The main function below is B2's (wf.research.b2.run.main) with
four changes, recorded in the design note: the arm list, the sequence builder, the generator fixed to LR1, and the
train_meta fields (no "informed_share"). The training-set statistics are computed separately (DR_datastats.py).

Resume (as B2): a run with DONE is skipped by the job script; a run with a saved final adapter resumes scoring from it;
a run without one retrains from the start after deleting partial score files. The final adapter is deleted after
DONE (no adapter is kept in DR).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import torch

from wf.research.b2 import run as B2R           # frozen B2 runner: train(), write_json()
from wf.research.dr import family as F
from wf.research.house import data as D
from wf.research.house import run as HR          # frozen B runner: encode, evaluate_loss, score_probes, load_model


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", required=True, help="local model snapshot path")
    ap.add_argument("--base-id", default="")
    ap.add_argument("--arm", required=True, choices=F.ARM_NAMES)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--mid-sets", default="bal,twin", help="probe sets scored at the midpoint ('' for none)")
    ap.add_argument("--stop-before-scoring", action="store_true", help="smoke only: imitate a job killed here")
    args = ap.parse_args(argv)
    args.gen = F.GEN                                     # read by nothing in train(); recorded in config
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {k: v for k, v in vars(args).items() if k not in ("out", "stop_before_scoring")}
    cfg["probes_sha"] = HR.file_sha(args.probes)
    cfg["git_commit"] = HR.sh(["git", "rev-parse", "HEAD"])
    cfgp = out / "config.json"
    if cfgp.exists() and json.load(open(cfgp)) != cfg:
        sys.exit(f"config in {cfgp} differs from this invocation; refusing to mix runs")
    B2R.write_json(cfg, cfgp, indent=1, sort_keys=True)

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
    seqs = F.build_sequences(args.arm, args.n_train, args.seed)
    val = F.build_sequences(args.arm, args.n_val, 10_000 + args.seed)
    enc_tr = [HR.encode(tok, s.text, s.spans, args.max_len) for s in seqs]
    enc_va = [HR.encode(tok, s.text, s.spans, args.max_len) for s in val]
    tm = {"n_seq": len(seqs), "n_main": len(seqs), "n_aux": 0, "tokens": int(sum(len(x[0]) for x in enc_tr)),
          "supervised_weight": float(sum(x[1].sum() for x in enc_tr)),
          "straddle_tokens": int(sum(x[2] for x in enc_tr)),
          "val_supervised_weight": float(sum(x[1].sum() for x in enc_va)),
          "n_val_obs": int(sum(len(s.spans) for s in val)),
          "data_sha": D.sha256_jsonl([[s.text, s.spans] for s in seqs]),
          "data_sec": round(time.time() - t_data, 1)}
    B2R.write_json(tm, out / "train_meta.json", indent=1)

    probes = [json.loads(l) for l in open(args.probes)]
    probes = [p for p in probes if p["gen"] == F.GEN]
    mid_sets = {s for s in args.mid_sets.split(",") if s}
    mid_probes = [p for p in probes if p["set"] in mid_sets]

    from peft import PeftModel
    rm = out / "run_meta.json"
    if rm.exists() and (out / "scores_final.jsonl").exists():        # finished but stopped before DONE
        if json.load(open(rm)).get("n_score_rows") == sum(1 for _ in open(out / "scores_final.jsonl")):
            shutil.rmtree(out / "adapter_final", ignore_errors=True)
            (out / "DONE").write_text("ok\n")
            return
    if (out / "adapter_final" / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(model, out / "adapter_final").to(device)
        if not (out / "val.json").exists():
            B2R.write_json({"val_loss_per_token": HR.evaluate_loss(model, tok, enc_va, device, args.bs),
                            "steps": None, "train_sec": None, "recomputed": True}, out / "val.json")
    else:
        for f in ("scores_mid.jsonl", "scores_final.jsonl", "val.json"):
            (out / f).unlink(missing_ok=True)
        model = B2R.train(args, tok, model, enc_tr, enc_va, out, device, tm["n_main"], mid_probes)
    if args.stop_before_scoring:
        return
    t_score = time.time()
    HR.score_probes(model, tok, probes, "P", device, out / "scores_final.jsonl")      # "P": untagged scoring
    meta["final_score_sec"] = round(time.time() - t_score, 1)
    n_rows = sum(1 for _ in open(out / "scores_final.jsonl"))
    expected = len(probes) * 3
    if n_rows != expected:
        sys.exit(f"scores_final has {n_rows} rows, expected {expected}")
    meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    meta["inputs"] = {"probes": cfg["probes_sha"], "data_sha": tm["data_sha"]}
    meta["n_score_rows"] = n_rows
    B2R.write_json(meta, out / "run_meta.json", indent=1)
    shutil.rmtree(out / "adapter_final", ignore_errors=True)
    (out / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
