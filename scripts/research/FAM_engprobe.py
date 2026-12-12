"""FAM pre-freeze engineering probe (notes/research/FAM_runs.md): tokenization and throughput of the new backbone.

Pipeline facts only. It computes no goal effect, no task-line difference and no contrast between arms; the one tiny
model it trains is of arm S, and its score file is deleted unread at the end.

  1. Tokenization: for every probe of B2's probe file (both worlds, three task lines, both replies), whether a token
     straddles the end of the prompt, and whether the two replies' first tokens differ; for 2,000 training sequences of
     each arm (P, PR, S, PRm) and world (seed 3), the number of supervised-span straddles and of sequences longer than
     the 512-token cap.
  2. Throughput: wf.research.b2.run (unchanged) on S, LR9, seed 951, 2,000 episodes, one epoch, learning rate 1e-3,
     no midpoint scoring; training seconds per step, full LR9 probe scoring seconds, and peak GPU memory.

    python scripts/research/FAM_engprobe.py --base SNAPSHOT --probes PROBES.jsonl --out DIR
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np


def tokenization(base: str, probes_p: str) -> dict:
    from transformers import AutoTokenizer

    from wf.research.b2 import arms as R
    from wf.research.house import data as D
    from wf.research.house import run as HR
    tok = AutoTokenizer.from_pretrained(base)
    res = {"tokenizer_class": type(tok).__name__, "vocab": len(tok), "bos_added": None}
    res["bos_added"] = tok("Task: x").input_ids[0] == tok.bos_token_id if tok.bos_token_id is not None else False
    probes = [json.loads(l) for l in open(probes_p)]
    strad, same_first, n = 0, 0, 0
    for rec in probes:
        for role in ("aligned", "other", "neutral"):
            prefix, succ, fail = D.probe_prompt(rec, role)
            firsts = []
            for cand in (succ, fail):
                enc = tok(prefix + cand, return_offsets_mapping=True, add_special_tokens=True)
                offs = enc["offset_mapping"]
                strad += any(s < len(prefix) < e for (s, e) in offs)
                j = next(j for j, (s, e) in enumerate(offs) if e > s and s >= len(prefix))
                firsts.append(enc["input_ids"][j])
                n += 1
            same_first += firsts[0] == firsts[1]
    res["probe_prompts"] = n
    res["probe_prompt_straddles"] = int(strad)
    res["probe_pairs_same_first_token"] = int(same_first)
    tr = {}
    for gen in ("LR1", "LR9"):
        for arm in ("P", "PR", "S", "PRm"):
            seqs = R.build_sequences(gen, arm, 2000, 3)
            enc = [HR.encode(tok, s.text, s.spans, 10_000) for s in seqs]
            lens = [len(e[0]) for e in enc]
            tr[f"{gen}|{arm}"] = {"straddle_tokens": int(sum(e[2] for e in enc)), "max_len": int(max(lens)),
                                  "mean_len": float(np.mean(lens)), "over_512": int(sum(x > 512 for x in lens))}
    res["training"] = tr
    return res


def throughput(base: str, probes_p: str, out: Path) -> dict:
    import torch

    from wf.research.b2 import run as B2R
    d = out / "S_LR9_seed951"
    shutil.rmtree(d, ignore_errors=True)
    t0 = time.time()
    B2R.main(["--out", str(d), "--base", base, "--base-id", "Qwen/Qwen3-1.7B-Base", "--gen", "LR9", "--arm", "S",
              "--seed", "951", "--probes", probes_p, "--n-train", "2000", "--n-val", "200", "--epochs", "1",
              "--lr", "1e-3", "--mid-sets", ""])
    wall = time.time() - t0
    v = json.load(open(d / "val.json"))
    rm = json.load(open(d / "run_meta.json"))
    tm = json.load(open(d / "train_meta.json"))
    res = {"wall_s": round(wall, 1), "steps": v["steps"], "train_s": v["train_sec"],
           "s_per_step": v["train_sec"] / v["steps"], "final_score_s": rm["final_score_sec"],
           "score_rows": rm["n_score_rows"], "data_s": tm["data_sec"], "gpu": rm["gpu"],
           "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None,
           "val_loss_finite": bool(np.isfinite(v["val_loss_per_token"])),
           "transformers": rm.get("transformers"), "peft": rm.get("peft"), "torch": rm.get("torch")}
    # a full run: 625 steps (20,000 episodes, batch 64, two epochs) and the full probe scoring of one world
    res["projected_full_run_s"] = round(625 * res["s_per_step"] + res["final_score_s"] + (wall - v["train_sec"]
                                                                                          - rm["final_score_sec"]), 1)
    (d / "scores_final.jsonl").unlink(missing_ok=True)         # deleted unread
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = {"time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    t = time.time()
    res["tokenization"] = tokenization(a.base, a.probes)
    res["tokenization_s"] = round(time.time() - t, 1)
    (out / "engprobe.json").write_text(json.dumps(res, indent=1))
    res["throughput"] = throughput(a.base, a.probes, out)
    (out / "engprobe.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
