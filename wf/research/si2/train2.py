"""SI2 training loop (SI2 design, section 7.2). Imports torch; tested on CPU on ICE (tiny model) and on GPU by the
smoke run.

Differences from B's `wf.research.house.run.train` (which SI imported unchanged):
  * The natural stream is B's exactly: the same generator ([seed, 5]), permutation per epoch, batch size, number of
    optimizer steps (ceil(n_natural / bs) x epochs), warm-up and cosine schedule, clipping, LoRA configuration and
    initialisation seed. Natural batches therefore hold the same trajectories in the same order in every arm of a
    seed.
  * The auxiliary stream is additive. Epoch e's items are permuted by a generator keyed on ([seed, 8, e]) and split
    into as many consecutive chunks as the epoch has natural batches (numpy.array_split); chunk j joins natural batch j.
    Every item is seen exactly once per epoch.
  * Loss of a step = (natural supervised NLL sum + auxiliary supervised NLL sum + LAMBDA x consistency sum) /
    (natural supervised token weight of the batch). With no auxiliary items the step is B's.
  * Consistency on a pair: at each reply token position j (the positions supervised in each member; their target
    tokens must be identical, else the pair is dropped and counted), 1/2 [KL(p_a || p_b) + KL(p_b || p_a)] over the
    full vocabulary, both members receiving gradient (symmetric consistency, as in R-Drop).
  * Only the final adapter is saved (no mid adapter), in bfloat16 (halves scratch use; the in-memory float32 adapter
    is used for scoring in the same process).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch


def _collate(seqs, pad_id, device):
    L = max(len(x[0]) for x in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    w = torch.zeros((len(seqs), L), dtype=torch.float32)
    for i, (x, wt, *_r) in enumerate(seqs):
        ids[i, : len(x)] = torch.tensor(x)
        att[i, : len(x)] = 1
        w[i, : len(x)] = torch.from_numpy(np.asarray(wt, dtype=np.float32))
    return ids.to(device), att.to(device), w.to(device)


def nll_sum(model, ids, att, w):
    """B's weighted_loss, (sum of -log p over weighted target tokens, sum of weights), with the softmax taken only at
    the supervised positions (same value, less memory)."""
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1]
    ww = w[:, 1:]
    r, c = torch.nonzero(ww > 0, as_tuple=True)
    lp = torch.log_softmax(logits[r, c].float(), dim=-1).gather(-1, ids[:, 1:][r, c].unsqueeze(-1)).squeeze(-1)
    return -(lp * ww[r, c]).sum(), ww.sum()


def reply_positions(w: np.ndarray) -> np.ndarray:
    """Positions t whose token is supervised (weight > 0); the distribution predicting token t sits at t - 1."""
    return np.nonzero(np.asarray(w) > 0)[0]


def pair_aligned(a, b) -> bool:
    """Both members' supervised tokens are the same token ids in the same order (same reply text, same tokens)."""
    pa, pb = reply_positions(a[1]), reply_positions(b[1])
    return pa.size > 0 and pa.size == pb.size and [a[0][i] for i in pa] == [b[0][i] for i in pb]


def consistency_sum(model, pairs, pad_id, device):
    """Sum over pairs and reply tokens of 1/2 [KL(a||b) + KL(b||a)] between next-token distributions."""
    seqs = [x for pr in pairs for x in pr]
    ids, att, _w = _collate(seqs, pad_id, device)
    logits = model(input_ids=ids, attention_mask=att).logits
    rows, cols = [], []
    for k, (a, b) in enumerate(pairs):                       # all a-positions first, then all b-positions, aligned
        rows.append(np.full(reply_positions(a[1]).size, 2 * k)); cols.append(reply_positions(a[1]) - 1)
    n = sum(len(x) for x in rows)
    for k, (a, b) in enumerate(pairs):
        rows.append(np.full(reply_positions(b[1]).size, 2 * k + 1)); cols.append(reply_positions(b[1]) - 1)
    r = torch.as_tensor(np.concatenate(rows), device=device)
    c = torch.as_tensor(np.concatenate(cols), device=device)
    lp = torch.log_softmax(logits[r, c].float(), dim=-1)
    la, lb = lp[:n], lp[n:]
    return 0.5 * ((la.exp() - lb.exp()) * (la - lb)).sum()   # 1/2 [KL(a||b) + KL(b||a)], summed


@torch.no_grad()
def pair_divergence(model, pairs, pad_id, device, bs: int = 32) -> float:
    """Mean consistency value per pair on held-out settled logged steps: how much the prediction still moves with the
    line where the penalty would act (so a penalty that had nothing to act on can be told from one that did not work)."""
    was = model.training
    model.eval()
    ok = [p for p in pairs if pair_aligned(*p)]
    tot = 0.0
    for i in range(0, len(ok), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            tot += float(consistency_sum(model, ok[i:i + bs], pad_id, device))
    model.train(was)
    return tot / max(len(ok), 1)


def aux_chunks(items_epoch: list, n_batches: int, seed: int, epoch: int) -> list:
    rng = np.random.default_rng([seed, 8, epoch])
    order = rng.permutation(len(items_epoch)) if items_epoch else np.array([], dtype=int)
    return [[items_epoch[int(i)] for i in part] for part in np.array_split(order, n_batches)]


def grad_norm(model) -> float:
    g = [p.grad.detach().norm() for p in model.parameters() if p.grad is not None]
    return float(torch.stack(g).norm())


def natural_batches(n: int, bs: int, rng) -> list:
    idx = rng.permutation(n)
    return [idx[i:i + bs] for i in range(0, n, bs)]


def train(args, tok, model, nat_enc: list, aux_enc: list, out: Path, device, lam: float, micro: int = 48):
    """nat_enc: B-style encodings (ids, weights, straddle) of the natural sequences. aux_enc[e]: per epoch, a list of
    ("nll", enc) or ("pair", enc_a, enc_b). Returns the trained PEFT model and training statistics."""
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(args.seed)
    cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0, bias="none",
                     target_modules="all-linear", task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    rng = np.random.default_rng([args.seed, 5])
    n_b = math.ceil(len(nat_enc) / args.bs)
    total = n_b * args.epochs
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    log = open(out / "train_log.jsonl", "w")
    stats = {"pairs_dropped_misaligned": 0, "pairs_used": 0, "aux_nll_items": 0, "steps": total}
    t0 = time.time()
    model.train()
    step = 0
    pad = tok.pad_token_id
    for ep in range(args.epochs):
        nb = natural_batches(len(nat_enc), args.bs, rng)
        chunks = aux_chunks(aux_enc[ep] if ep < len(aux_enc) else [], len(nb), args.seed, ep)
        for j, bidx in enumerate(nb):
            ids, att, w = _collate([nat_enc[int(i)] for i in bidx], pad, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                num, den = nll_sum(model, ids, att, w)
            den = den.detach().clamp_min(1e-6)
            (num / den).backward()
            log_step = (step + 1) % 20 == 0 or step + 1 == total
            g_nat = grad_norm(model) if log_step else None
            nat_loss = float((num / den).detach())
            aux_nll = [it[1] for it in chunks[j] if it[0] == "nll"]
            pairs = [(it[1], it[2]) for it in chunks[j] if it[0] == "pair"]
            ok_pairs = [pr for pr in pairs if pair_aligned(*pr)]
            stats["pairs_dropped_misaligned"] += len(pairs) - len(ok_pairs)
            stats["pairs_used"] += len(ok_pairs)
            stats["aux_nll_items"] += len(aux_nll)
            aux_val, con_val = 0.0, 0.0
            for i in range(0, len(aux_nll), micro):
                a_ids, a_att, a_w = _collate(aux_nll[i:i + micro], pad, device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    an, _ = nll_sum(model, a_ids, a_att, a_w)
                (an / den).backward()
                aux_val += float((an / den).detach())
            for i in range(0, len(ok_pairs), micro // 2):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    cs = consistency_sum(model, ok_pairs[i:i + micro // 2], pad, device)
                (lam * cs / den).backward()
                con_val += float((lam * cs / den).detach())
            g_tot = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0 or step == total:
                log.write(json.dumps({"step": step, "epoch": ep, "loss_nat": nat_loss, "loss_aux": aux_val,
                                      "loss_con": con_val, "grad_natural": g_nat, "grad_total": float(g_tot), "lr": sched.get_last_lr()[0],
                                      "sec": round(time.time() - t0, 1)}) + "\n"); log.flush()
    log.close()
    stats["train_sec"] = round(time.time() - t0, 1)
    return model, stats


def save_adapter_bf16(model, path: Path) -> None:
    """Save the final adapter, then rewrite its weights in bfloat16 (about 47 MB instead of 93 MB)."""
    import os
    tmp = Path(str(path) + ".tmp")
    model.save_pretrained(tmp)
    from safetensors.torch import load_file, save_file
    f = tmp / "adapter_model.safetensors"
    sd = {k: v.to(torch.bfloat16) for k, v in load_file(str(f)).items()}
    save_file(sd, str(f), metadata={"format": "pt"})
    os.replace(tmp, path)                    # a killed job leaves no half-written adapter
