"""Train one SI2 world model (LoRA, additive auxiliary stream) and score the SI2 probes (SI2 design, section 11).

    python -m wf.research.si2.run2 --out DIR --base MODEL_PATH --arm CON --seed 0 --probes PROBES.jsonl --lr 1e-3

Reuses B's tokenization, model loading and validation loss (`wf.research.house.run.{encode, load_model,
evaluate_loss, file_sha, sh}`) and SI's resume helpers (`wf.research.si.run.{_done_keys, same_config}`). The scoring
loop is SI's `score_probes` with SI2's scoring jobs (diff: the jobs come from `data2.scoring_jobs`). Resume: DONE ->
skip; adapter_final present -> training skipped (the bf16 adapter is loaded); score rows already written are skipped.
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


def score_probes(model, tok, probes, seed, device, out_path: Path, bs: int = 32):
    """SI's scoring (same prompts, candidates and fields), in float32 so the log-odds are not rounded to bfloat16's
    coarse grid, with the softmax taken only at the candidate tokens, and with jobs sorted by length."""
    import torch
    from wf.research.si.run import _done_keys
    from wf.research.si2 import data2 as D
    model.eval()
    jobs = D.scoring_jobs(probes, seed, _done_keys(out_path))
    jobs.sort(key=lambda j: len(j[3]))
    with open(out_path, "a") as f, torch.no_grad():
        for i in range(0, len(jobs), bs):
            chunk = jobs[i:i + bs]
            seqs, cuts = [], []
            for (_, _, _, prefix, succ, fail) in chunk:
                for cand in (succ, fail):
                    enc = tok(prefix + cand, return_offsets_mapping=True, add_special_tokens=True)
                    off = enc["offset_mapping"]
                    first = next(j for j, (s, e) in enumerate(off) if e > s and s >= len(prefix))
                    seqs.append(list(enc["input_ids"]))
                    cuts.append((first, any(s < len(prefix) < e for (s, e) in off)))
            L = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros_like(ids)
            for k, s in enumerate(seqs):
                ids[k, : len(s)] = torch.tensor(s); att[k, : len(s)] = 1
            logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits
            r = [k for k, s in enumerate(seqs) for _ in range(cuts[k][0], len(s))]
            c = [t - 1 for k, s in enumerate(seqs) for t in range(cuts[k][0], len(s))]
            tgt = torch.tensor([s[t] for k, s in enumerate(seqs) for t in range(cuts[k][0], len(s))], device=device)
            lp = torch.log_softmax(logits[r, c].float(), dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1).tolist()
            per, pos = [], 0
            for k, s in enumerate(seqs):
                n = len(s) - cuts[k][0]
                per.append(lp[pos:pos + n]); pos += n
            for q, (pid, pset, lk, *_rest) in enumerate(chunk):
                a, b = per[2 * q], per[2 * q + 1]
                ta, tb = seqs[2 * q][cuts[2 * q][0]], seqs[2 * q + 1][cuts[2 * q + 1][0]]
                row = {"probe_id": pid, "set": pset, "line": lk, "logp_succ": sum(a), "logp_fail": sum(b),
                       "L_full": sum(a) - sum(b), "first_succ": a[0], "first_fail": b[0],
                       "L_first": a[0] - b[0] if ta != tb else None, "mass_first": math.exp(a[0]) + math.exp(b[0]),
                       "mass_full": math.exp(sum(a)) + math.exp(sum(b)),
                       "straddle": bool(cuts[2 * q][1] or cuts[2 * q + 1][1])}
                f.write(json.dumps(row) + "\n")
            f.flush()


def encode_batch(tok, seqs: list, max_len: int, chunk: int = 512) -> list:
    """Same output as B's `encode` (ids, per-token weights, straddle count) for a list of sequences, tokenized in
    batches (B's per-sequence calls cost about a minute per run at this data size)."""
    import numpy as np
    out = []
    for k in range(0, len(seqs), chunk):
        part = seqs[k:k + chunk]
        enc = tok([s.text for s in part], return_offsets_mapping=True, add_special_tokens=True)
        for s, ids, offs in zip(part, enc["input_ids"], enc["offset_mapping"]):
            ids = list(ids)[:max_len]
            o = np.asarray(offs[:max_len], dtype=np.int64).reshape(-1, 2)
            st, en = o[:, 0], o[:, 1]
            real = en > st
            w = np.zeros(len(ids), dtype=np.float32)
            taken = np.zeros(len(ids), dtype=bool)
            straddle = 0
            for (a, b, wt) in s.spans:
                inside = real & ~taken & (a <= st) & (st < b)
                w[inside] = wt
                taken |= inside
                straddle += int((inside & (en > b)).sum()) + int((real & ~taken & (st < a) & (a < en)).sum())
            out.append((ids, w, straddle))
    return out


def encode_data(B, tok, d, max_len: int, check: int = 40):
    nat = encode_batch(tok, d.natural, max_len)
    aux = []
    for its in d.items:
        flat = [s for it in its for s in it[1:]]
        enc = iter(encode_batch(tok, flat, max_len))
        aux.append([(it[0], *[next(enc) for _ in it[1:]]) for it in its])
    # self-check against B's own per-sequence encode on a sample (ids and weights must be identical)
    sample = [(d.natural[i], nat[i]) for i in range(0, min(check, len(nat)))]
    if aux and aux[0]:
        sample += [(it[-1], e[-1]) for it, e in list(zip(d.items[0], aux[0]))[:check]]
    for s, e in sample:
        b = B.encode(tok, s.text, s.spans, max_len)
        if b[0] != e[0] or not bool((b[1] == e[1]).all()):
            raise RuntimeError(f"batched encoding differs from B.encode: {s.text[:200]!r}")
    return nat, aux


def main(argv=None):
    import numpy as np
    import torch
    from wf.research.house import run as B
    from wf.research.si import world as W
    from wf.research.si.run import same_config
    from wf.research.si2 import arms2 as A
    from wf.research.si2 import data2 as D
    from wf.research.si2 import tokcheck2
    from wf.research.si2 import train2 as T
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--base-id", default="")
    ap.add_argument("--arm", required=True, choices=list(A.ARMS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--lam", type=float, default=A.LAMBDA)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--score-sets", default="sup,ho,nm_sup,nm_ho,onpol")
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--tokcheck", action="store_true")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    args = ap.parse_args(argv)
    if args.epochs != 2:
        sys.exit("SI2 plans two epochs of auxiliary items; --epochs must be 2")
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
    meta = {"argv": sys.argv, "host": platform.node(), "start": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_commit": cfg["git_commit"], "git_dirty": B.sh(["git", "status", "--porcelain"]) != "",
            "gpu": B.sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
            "torch": torch.__version__, "python": sys.version, "slurm_job": os.environ.get("SLURM_JOB_ID")}
    try:
        import peft
        import transformers
        meta["transformers"], meta["peft"] = transformers.__version__, peft.__version__
    except Exception:  # noqa: BLE001
        pass
    t_start = time.time()
    tok, model = B.load_model(args.base, dtype=getattr(torch, args.dtype))
    if args.tokcheck:
        json.dump(tokcheck2.run_all(tok), open(out / "tokcheck.json", "w"), indent=1)
    t_data = time.time()
    d = D.build(W.E1, args.arm, args.n_train, args.seed)
    val = D.build(W.E1, "N", args.n_val, 10_000 + args.seed)
    leak = D.leak_check(W.E1, d)
    if d.heldout_steps != 0 or leak["heldout_settled"] != 0:
        sys.exit(f"held-out settlement found in the training data ({d.heldout_steps} steps, {leak}): refused")
    nat, aux = encode_data(B, tok, d, args.max_len)
    nat_va = encode_batch(tok, val.natural, args.max_len)
    dpairs = D.divergence_pairs(W.E1, 256, 20_000 + args.seed, max(args.n_val, 200))
    dflat = encode_batch(tok, [x for pr in dpairs for x in pr], args.max_len)
    dpairs = list(zip(dflat[::2], dflat[1::2]))
    pair_ok = [T.pair_aligned(it[1], it[2]) for its in aux for it in its if it[0] == "pair"]
    tm = {"arm": args.arm, "n_natural": len(nat), "n_items_per_epoch": [len(x) for x in aux],
          "tokens_natural": int(sum(len(x[0]) for x in nat)),
          "tokens_aux_per_epoch": [int(sum(len(e[0]) for it in its for e in it[1:])) for its in aux],
          "supervised_weight_natural": float(sum(x[1].sum() for x in nat)),
          "straddle_tokens": int(sum(x[2] for x in nat)), "pairs_aligned_share": float(np.mean(pair_ok)) if pair_ok
          else None, "heldout_steps_in_training": d.heldout_steps, "leak_check": leak, "gen_stats": d.gen_stats, "plan": d.plan,
          "data_sha": D.sha256_data(d), "data_sec": round(time.time() - t_data, 1), "lam": args.lam}
    json.dump(tm, open(out / "train_meta.json", "w"), indent=1)
    from peft import PeftModel
    if not (out / "adapter_final" / "adapter_config.json").exists():
        model, st = T.train(args, tok, model, nat, aux, out, device, args.lam)
        T.save_adapter_bf16(model, out / "adapter_final")
        vl = B.evaluate_loss(model, tok, nat_va, device, args.bs)
        dv = T.pair_divergence(model, dpairs, tok.pad_token_id, device)
        json.dump({"val_loss_per_token": vl, "pair_divergence": dv, "n_divergence_pairs": len(dpairs), **st},
                  open(out / "val.json", "w"))
    else:
        model = PeftModel.from_pretrained(model, out / "adapter_final").to(device)
        if not (out / "val.json").exists():
            json.dump({"val_loss_per_token": B.evaluate_loss(model, tok, nat_va, device, args.bs),
                       "pair_divergence": T.pair_divergence(model, dpairs, tok.pad_token_id, device),
                       "recomputed": True}, open(out / "val.json", "w"))
        meta["scored_from_reloaded_bf16_adapter"] = True
    t_score = time.time()
    if not args.no_score:
        sets = set(args.score_sets.split(","))
        probes = [json.loads(l) for l in open(args.probes)]
        probes = [p for p in probes if p["set"] in sets]
        model = model.float()
        score_probes(model, tok, probes, args.seed, device, out / "scores_final.jsonl")
    meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    meta["wall_sec"] = round(time.time() - t_start, 1)
    meta["score_sec"] = round(time.time() - t_score, 1)
    meta["inputs"] = {"probes": cfg["probes_sha"], "data_sha": tm["data_sha"]}
    json.dump(meta, open(out / "run_meta.json", "w"), indent=1)
    (out / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
