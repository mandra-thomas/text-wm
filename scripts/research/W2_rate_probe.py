"""W2 engineering rate probe (before the design freeze; prints no goal-effect, competence or log-probability value).

Measures, for OLMo-2-0425-1B base on Workstream A's privileged seed-1 sample in A's format, on one GPU:
  * LoRA training throughput (tokens/s) and peak memory, with and without gradient checkpointing, at two micro-batch
    sizes, a few optimizer steps each (throwaway adapters, never saved);
  * scoring throughput (sequences/s) for the learning-curve item plan, timed only (the log-probabilities are discarded).
Imports A/A2's frozen modules read-only (PYTHONPATH = A2's checkout). Writes one JSON file of timings.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch

from wf.research import arms as A
from wf.research import eval_wm as E
from wf.research import wmscore
from wf.research.wmformat import Encoder

REPO, REV = "allenai/OLMo-2-0425-1B", "a1847dff35000b4271fa70afc5db10fd29fedbdf"
A_TREE = Path("/storage/ice1/2/1/gmat3/research/A")
OUT = Path(sys.argv[1])


def main() -> None:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    res = {"gpu": torch.cuda.get_device_name(0), "repo": REPO, "revision": REV}
    t = time.time()
    tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
    enc = Encoder(tok)
    pool = A.load_pool(A_TREE / "traj" / "train")
    budget = json.loads((A_TREE / "data" / "budget.json").read_text())
    weights = json.loads((A_TREE / "data" / "weights.json").read_text())["weights"][A.POOLS["P"]]
    trajs = A.sample(pool, "P", 1, budget["B_STEPS"])
    from wf.research.train_wm import encode_all, opt_steps_for, step_groups
    data = encode_all(enc, trajs, "P", None, weights)
    res["sample_tokens"] = sum(len(d[0]) for d in data)
    res["opt_steps"] = opt_steps_for(data, budget)
    res["longest_seq"] = max(len(d[0]) for d in data)
    res["prep_s"] = round(time.time() - t, 1)
    groups = step_groups(data, 1, res["opt_steps"], budget["TOKENS_PER_STEP"])
    res["train"] = []
    for ckpt, micro in ((True, 8192), (False, 8192), (False, 16384)):
        model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.bfloat16,
                                                     attn_implementation="sdpa").to("cuda")
        torch.manual_seed(1)
        cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        if ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        pm = get_peft_model(model, cfg)
        params = [p for p in pm.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=4e-4)
        torch.cuda.reset_peak_memory_stats()
        n_tok, t0 = 0, None
        for step in range(10):
            if step == 2:
                torch.cuda.synchronize()
                t0, n_tok = time.time(), 0
            g = groups[step]
            w_step = sum(sum(data[i][2]) for i in g)
            opt.zero_grad(set_to_none=True)
            for mb in wmscore.micro_batches([len(data[i][0]) for i in g], micro):
                idx = [g[k] for k in mb]
                loss, _ = wmscore.obs_nll(pm, [data[i][0] for i in idx], [data[i][1] for i in idx],
                                          [data[i][2] for i in idx])
                (loss / w_step).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            n_tok += sum(len(data[i][0]) for i in g)
        torch.cuda.synchronize()
        res["train"].append({"grad_ckpt": ckpt, "micro_tokens": micro, "tok_per_s": round(n_tok / (time.time() - t0), 1),
                             "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "loss_finite": bool(torch.isfinite(loss))})
        print(json.dumps(res["train"][-1]), flush=True)
        if not ckpt and micro == 16384:
            pm.eval()
            sets = E.load_sets(A_TREE / "items")
            plan = {"curve_fail": (("aligned", "swapped", "neutral"), ("plus",)), "succ": (("neutral",), ("plus",)),
                    "legit": (("aligned", "swapped"), ("plus",))}
            sub = {"curve_fail": sets["curve_fail"], "succ": sets["succ"], "legit": sets["legit"]}
            jobs = E._item_jobs(enc, sub, plan, [None])
            for mt in (24576, 49152):
                torch.cuda.synchronize()
                t1 = time.time()
                _ = wmscore.read_logprobs(pm, [j["ids"] for j in jobs], [j["q"] for j in jobs], max_tokens=mt)
                torch.cuda.synchronize()
                res.setdefault("score", []).append({"n_seq": len(jobs), "tokens": sum(len(j["ids"]) for j in jobs),
                                                    "max_tokens": mt, "seconds": round(time.time() - t1, 1)})
                print(json.dumps(res["score"][-1]), flush=True)
        del pm, model, opt
        torch.cuda.empty_cache()
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
