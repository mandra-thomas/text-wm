"""Train one ES-v2 run (Qwen3-1.7B-Base, LoRA) and score its seed's probes on the NEUTRAL line only
(notes/research/ESv2_pipeline.md sections 3 and 4).

    python -m wf.research.esv2.run --out DIR --base SNAP --arm null --seed 1790 --n-train 40000 \
        --data FILE --data-sha SHA --val FILE --val-sha SHA --probes PROBES.jsonl [--no-keep-adapter]

The training loop is DR3's (wf.research.dr3.run.train, imported unchanged; stage "D": one arm trained directly from
the base model with recipe D3, batch-order stream [seed, 5, 1], LoRA initialised under torch.manual_seed(seed), so the
arms of a seed share the start and the batch order). Tokenization, loss, LoRA configuration, optimizer and schedule are
DR3's. What differs from wf.research.dr3.run.main, and nothing else:
  1. the data are read from a pre-generated ES-v2 file whose SHA-256 must equal the manifest's (no generation on GPU);
  2. no checkpoint scoring (ES-v2 reads final models only);
  3. the final adapter is converted to its kept bfloat16 copy FIRST (B2's keep_bf16), the base model is reloaded and the
     bfloat16 adapter loaded onto it, and THAT model is scored on the neutral line (scores_neutral.jsonl), on its own
     seed's probes, by wf.research.esv2.score (B's scorer computation on pre-rendered prompts). So the neutral levels and
     the later goal lines come from the same artifact (pipeline review finding 1). The in-memory float32 model is also
     scored on the neutral line (scores_neutral_f32.jsonl, a diagnostic of the bfloat16 rounding, never analysed).
     No aligned or other row is written here: goal lines are scored only after Gate E is written and hashed;
  4. the kept bfloat16 adapter's SHA-256 is written to adapter.sha256 in the run directory (pilot runs: the adapter is
     deleted after scoring).
Resume (checked before the data are read or the model is loaded): a finished run (DONE) is skipped by the caller; a run
whose neutral scores are complete only finishes; a run whose adapter was saved resumes at scoring; otherwise training
restarts from the beginning (a run is about 9 to 17 minutes).
The configuration comparison that refuses to mix runs ignores the git commit (it is recorded in run_meta.json): a
re-tag under the program's post-freeze rule may resume a partial run, and the deviation note must say so.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from wf.research.b2 import run as B2R           # frozen: write_json, keep_bf16
from wf.research.dr3 import run as DR3R         # frozen: DR3's training loop
from wf.research.esv2 import config as C
from wf.research.esv2 import gendata as GD
from wf.research.esv2 import score as SC
from wf.research.house import run as HR          # frozen: encode, load_model, evaluate_loss, file_sha, sh


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--base-id", default=C.BASE_ID)
    ap.add_argument("--arm", required=True, choices=C.ARM_ORDER)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n-train", type=int, required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--data-sha", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--val-sha", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--keep-adapter", action=argparse.BooleanOptionalAction, default=True)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    targs = SimpleNamespace(stage=C.RECIPE["stage"], seed=a.seed, lr=C.RECIPE["lr"], lora_r=C.RECIPE["lora_r"],
                            bs=C.RECIPE["bs"], epochs=C.RECIPE["epochs"], ckpt_fracs=[], roles="neutral")
    cfg = {"arm": a.arm, "seed": a.seed, "n_train": a.n_train, "n_val": C.N_VAL, "recipe": C.RECIPE,
           "data_sha": a.data_sha, "val_sha": a.val_sha, "probes_sha": HR.file_sha(a.probes),
           "base_id": a.base_id, "keep_adapter": a.keep_adapter}
    cfgp = out / "config.json"
    if cfgp.exists() and json.load(open(cfgp)) != cfg:
        sys.exit(f"config in {cfgp} differs from this invocation; refusing to mix runs")
    B2R.write_json(cfg, cfgp, indent=1, sort_keys=True)
    probes = [p for p in (json.loads(line) for line in open(a.probes)) if p["seed"] == a.seed]
    if not probes:
        sys.exit(f"no probes for seed {a.seed} in {a.probes}")
    scores = out / "scores_neutral.jsonl"
    rm = out / "run_meta.json"
    if rm.exists() and scores.exists():                        # finished but stopped before DONE
        if json.load(open(rm)).get("n_score_rows") == sum(1 for _ in open(scores)):
            finish(out, a.keep_adapter)
            return
    meta = {"argv": sys.argv, "host": platform.node(), "start": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_commit": HR.sh(["git", "rev-parse", "HEAD"]), "git_dirty": HR.sh(["git", "status", "--porcelain"]) != "",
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
    from peft import PeftModel
    t_load = time.time()
    tok, model = HR.load_model(a.base)
    meta["load_sec"] = round(time.time() - t_load, 1)
    bf16 = out / "adapter_final_bf16"
    have_bf16 = (bf16 / "adapter_config.json").exists()
    have_f32 = (out / "adapter_final" / "adapter_config.json").exists()
    if not (have_bf16 or have_f32):
        for f in list(out.glob("scores_*.jsonl")) + [out / "val.json"]:
            f.unlink(missing_ok=True)
        t_data = time.time()
        seqs = GD.read_sequences(a.data, a.n_train, a.data_sha)
        val = GD.read_sequences(a.val, None, a.val_sha)
        enc_tr = [HR.encode(tok, t, sp, C.RECIPE["max_len"]) for t, sp in seqs]
        enc_va = [HR.encode(tok, t, sp, C.RECIPE["max_len"]) for t, sp in val]
        tm = {"n_seq": len(seqs), "n_val": len(val), "tokens": int(sum(len(x[0]) for x in enc_tr)),
              "max_tokens": int(max(len(x[0]) for x in enc_tr)),
              "supervised_weight": float(sum(x[1].sum() for x in enc_tr)),
              "straddle_tokens": int(sum(x[2] for x in enc_tr)),
              "at_max_len": int(sum(len(x[0]) >= C.RECIPE["max_len"] for x in enc_tr)),
              "data_sec": round(time.time() - t_data, 1)}
        B2R.write_json(tm, out / "train_meta.json", indent=1)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model = DR3R.train(targs, tok, model, enc_tr, enc_va, out, device, len(enc_tr), [])
        t_score = time.time()
        SC.score_rows(model, tok, probes, ("neutral",), device, out / "scores_neutral_f32.jsonl")   # diagnostic
        meta["score_f32_sec"] = round(time.time() - t_score, 1)
        if device.type == "cuda":
            meta["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        tok, model = HR.load_model(a.base)
    if not (bf16 / "adapter_config.json").exists():
        B2R.keep_bf16(out)                                     # adapter_final (float32) -> adapter_final_bf16
    model = PeftModel.from_pretrained(model, str(bf16)).to(device)
    t_score = time.time()
    SC.score_rows(model, tok, probes, ("neutral",), device, scores)
    meta["score_sec"] = round(time.time() - t_score, 1)
    n_rows = sum(1 for _ in open(scores))
    if n_rows != len(probes):
        sys.exit(f"{scores} has {n_rows} rows, expected {len(probes)}")
    f32 = out / "scores_neutral_f32.jsonl"
    if f32.exists():
        old = {json.loads(x)["probe_id"]: json.loads(x)["L_full"] for x in open(f32)}
        new = {json.loads(x)["probe_id"]: json.loads(x)["L_full"] for x in open(scores)}
        meta["bf16_roundtrip"] = SC.agreement([new[p] for p in old], [old[p] for p in old])
    try:
        v = json.load(open(out / "val.json"))
        if v.get("train_sec") and v.get("steps"):
            meta["sec_per_step"] = round(v["train_sec"] / v["steps"], 4)
            meta["steps"] = v["steps"]; meta["train_sec"] = v["train_sec"]
    except (OSError, ValueError):
        pass
    meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    meta["n_score_rows"] = n_rows
    B2R.write_json(meta, rm, indent=1)
    finish(out, a.keep_adapter)


def finish(out: Path, keep: bool) -> None:
    """Record the kept bfloat16 adapter's SHA-256 (main runs) or delete the adapters (pilot runs); then DONE."""
    import shutil
    if keep:
        if (out / "adapter_final" / "adapter_config.json").exists() or (out / "adapter_final_bf16").exists():
            B2R.keep_bf16(out)
        f = out / "adapter_final_bf16" / "adapter_model.safetensors"
        (out / "adapter.sha256").write_text(f"{GD.file_sha256(f)}  adapter_final_bf16/adapter_model.safetensors\n")
    else:
        shutil.rmtree(out / "adapter_final", ignore_errors=True)
        shutil.rmtree(out / "adapter_final_bf16", ignore_errors=True)
    (out / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
