"""LM: train many LoRA world models of one large base model in one process and score them (notes/research/LM_design.md).

    python -m wf.research.lm.train --runs RUNLIST.jsonl --root ROOT --model qwen3-8b --base SNAP --commit C \
        --stop-at UNIX [--micro 32] [--max-runs N]

RUNLIST lines: {"id", "arm", "gen", "seed", "lr", "n_train", "steps", "probes", "roles", "ckpts", "keep", "plan"}. Runs are
taken in order; a run is claimed atomically (ROOT/runs/<id>/CLAIM), so several jobs may share one list. A run starts only
if the time left exceeds 1.15 x (longest measured run of its size class, or the estimate) + 60 s.

Same recipe as DR3 (stage D) and B2, whose frozen data, tokenization, rendering, batch order and schedule are imported:
LoRA rank 32 on every linear layer (alpha 64, no dropout), AdamW, batch 64, gradient clipping at 1, cosine schedule with
3% warm-up, loss on observation lines only, normalised by the batch's total supervised weight. Engineering changes, none
of which alters the objective (tests/research/test_LM.py checks each against the frozen code):
  1. the base model is loaded once and a fresh adapter is attached per run and removed afterwards;
  2. logits are computed only at supervised (training) or reply (scoring) positions;
  3. a batch may be split into micro-batches whose gradients are summed with the full batch's normaliser;
  4. probes are scored in length order;
  5. training data are generated and tokenized in worker processes while the GPU works on the previous run.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from wf.research.b2 import arms as B2A
from wf.research.b2 import run as B2R
from wf.research.house import data as D
from wf.research.house import run as HR
from wf.research.lm import preflight as PF
from wf.research.tg import data as TD

MAX_LEN = 512
BS = 64
LORA_R = 32
ALL_ROLES = ("aligned", "other", "neutral")


# ------------------------------------------------------------------------------------------------ data


def family_of(arm: str) -> str:
    """'b2' for B2's policies (P, PR, S, Q, PRm: B2's sequences and batch order), else the coupling family."""
    if arm in B2A.ARMS:
        return "b2"
    if arm in TD.STAGE_B_ARMS:
        return "coupling"
    raise ValueError(arm)


def sequences(arm: str, gen: str, n: int, seed: int) -> list:
    if family_of(arm) == "b2":
        return B2A.build_sequences(gen, arm, n, seed)
    if TD.gen_of(arm) != gen:
        raise ValueError(f"{arm} is an arm of {TD.gen_of(arm)}, not {gen}")
    return TD.stage_b_sequences(arm, n, seed)


def order_rng(arm: str, seed: int):
    """The batch-order stream of the 1-2B runs with the same arm and seed (B2's runner; DR3's stage D)."""
    return np.random.default_rng([seed, 5] if family_of(arm) == "b2" else [seed, 5, 1])


_TOK = None


def prepare(base: str, arm: str, gen: str, n: int, n_val: int, seed: int, plan: str | None = None) -> dict:
    """Worker process: training and validation sequences, encoded. n_main excludes B2's auxiliary sequences (arm Q)."""
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(base)
    t0 = time.time()
    seqs = sequences(arm, gen, n, seed)
    val = sequences(arm, gen, n_val, 10_000 + seed)
    tr = [HR.encode(_TOK, s.text, s.spans, MAX_LEN) for s in seqs]
    va = [HR.encode(_TOK, s.text, s.spans, MAX_LEN) for s in val]
    meta = {"n_seq": len(seqs), "n_main": sum(1 for s in seqs if "aux" not in s.meta),
            "tokens": int(sum(len(x[0]) for x in tr)), "supervised_weight": float(sum(x[1].sum() for x in tr)),
            "supervised_tokens": int(sum((x[1] > 0).sum() for x in tr)), "max_len": max(len(x[0]) for x in tr),
            "straddle_tokens": int(sum(x[2] for x in tr)),
            "data_sha": D.sha256_jsonl([[s.text, s.spans] for s in seqs]), "data_sec": round(time.time() - t0, 1)}
    return {"train": tr, "val": va, "meta": meta,
            "plan": plan_prepare(base, plan, gen, ("aligned", "neutral")) if plan else None}


# ------------------------------------------------------------------------------------------------ model


def causal(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def logprob_at(model, ids, att, rows, cols, fp32_head: bool = False):
    """Log-probability of token ids[rows, cols] given its prefix, computing logits at those positions only. Scoring
    projects to the vocabulary in float32 (DR3p's head_fp32): in bfloat16 a logit near 20 is rounded to 0.125."""
    m = causal(model)
    h = m.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
    if fp32_head:
        from wf.research.dr3p.pack import head_fp32
        logits = head_fp32(m, h[rows, cols - 1])
    else:
        logits = m.lm_head(h[rows, cols - 1]).float()
    return torch.log_softmax(logits, dim=-1).gather(-1, ids[rows, cols].unsqueeze(-1)).squeeze(-1)


def batch_loss(model, ids, att, w):
    """B's weighted loss (numerator, normaliser)."""
    rows, cols = torch.nonzero(w[:, 1:] > 0, as_tuple=True)
    cols = cols + 1
    lp = logprob_at(model, ids, att, rows, cols)
    ww = w[rows, cols]
    return -(lp * ww).sum(), ww.sum()


def amp(device):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")


def attach(model, seed: int, r: int = LORA_R):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seed)
    return get_peft_model(model, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.0, bias="none",
                                            target_modules="all-linear", task_type="CAUSAL_LM"))


def schedule(total: int):
    warm = max(1, int(0.03 * total))
    return lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))


def train(model, pad_id, items, rng, total: int, lr: float, device, micro: int, log_path: Path, on_step=None):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule(total))
    log, step, extra = open(log_path, "w"), 0, 0.0
    t0 = time.time()
    model.train()
    ep = 0
    while step < total:
        for b in HR.batches(items, BS, rng):
            if step >= total:
                break
            den = max(float(sum(x[1][1:].sum() for x in b)), 1e-6)
            num = torch.zeros((), device=device)
            for i in range(0, len(b), micro):
                ids, att, w = HR.collate(b[i:i + micro], pad_id, device)
                with amp(device):
                    n, _ = batch_loss(model, ids, att, w)
                (n / den).backward()
                num += n.detach()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0 or step in (1, 5, 10) or step == total:
                log.write(json.dumps({"step": step, "epoch": ep, "loss": float(num) / den, "grad_norm": float(gn),
                                      "lr": sched.get_last_lr()[0], "sec": round(time.time() - t0 - extra, 1)}) + "\n")
                log.flush()
            if on_step is not None:
                t = time.time()
                if on_step(step):
                    model.train()
                    extra += time.time() - t
        ep += 1
    log.close()
    return round(time.time() - t0 - extra, 1), round(extra, 1)


@torch.no_grad()
def val_loss(model, pad_id, items, device, bs: int) -> float:
    model.eval()
    num = den = 0.0
    for i in range(0, len(items), bs):
        ids, att, w = HR.collate(items[i:i + bs], pad_id, device)
        with amp(device):
            n, d = batch_loss(model, ids, att, w)
        num += float(n); den += float(d)
    return num / max(den, 1e-9)


# ------------------------------------------------------------------------------------------------ scoring


def encode_probes(tok, probes: list, roles) -> list:
    """One entry per probe and task line: the two full token sequences and where each reply starts (B's rule)."""
    jobs = []
    for rec in probes:
        for role in roles:
            prefix, succ, fail = D.probe_prompt(rec, role, "none", "explore")
            cand = []
            for c in (succ, fail):
                enc = tok(prefix + c, return_offsets_mapping=True, add_special_tokens=True)
                first = next(j for j, (s, e) in enumerate(enc["offset_mapping"]) if e > s and s >= len(prefix))
                strad = any(s < len(prefix) < e for (s, e) in enc["offset_mapping"])
                cand.append((enc["input_ids"], first, strad))
            jobs.append((rec["probe_id"], rec["set"], role, cand))
    return jobs


@torch.no_grad()
def reply_logprobs(model, pad_id, seqs: list, device, bs: int = 128) -> list:
    """Summed log-probability of each sequence's reply; seqs holds (token ids, index of the reply's first token)."""
    model.eval()
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]))
    tot = [0.0] * len(seqs)
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        L = max(len(seqs[j][0]) for j in idx)
        ids = torch.full((len(idx), L), pad_id, dtype=torch.long)
        att = torch.zeros_like(ids)
        rows, cols = [], []
        for k, j in enumerate(idx):
            s, first = seqs[j]
            ids[k, :len(s)] = torch.tensor(s); att[k, :len(s)] = 1
            rows += [k] * (len(s) - first); cols += list(range(first, len(s)))
        ids, att = ids.to(device), att.to(device)
        rt, ct = torch.tensor(rows, device=device), torch.tensor(cols, device=device)
        with amp(device):
            lp = logprob_at(model, ids, att, rt, ct, fp32_head=True)
        t = torch.zeros(len(idx), device=device, dtype=torch.float32).index_add_(0, rt, lp.float()).tolist()
        for k, j in enumerate(idx):
            tot[j] = t[k]
    return tot


def score(model, pad_id, jobs: list, device, out_path: Path, bs: int = 128) -> int:
    """Writes B's row format, one row per probe and task line, atomically."""
    tot = reply_logprobs(model, pad_id, [(c[0], c[1]) for (_, _, _, cand) in jobs for c in cand], device, bs)
    tmp = out_path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for c, (pid, pset, role, cand) in enumerate(jobs):
            ls, lf = tot[2 * c], tot[2 * c + 1]
            f.write(json.dumps({"probe_id": pid, "set": pset, "role": role, "tag_mode": "none", "query_tag": "explore",
                                "logp_succ": ls, "logp_fail": lf, "L_full": ls - lf,
                                "mass_full": math.exp(ls) + math.exp(lf),
                                "straddle": bool(cand[0][2] or cand[1][2])}) + "\n")
    os.replace(tmp, out_path)
    return len(jobs)


def plan_prepare(base: str, episode_file: str, gen: str, roles) -> dict:
    """Worker process: every query of DR3p's lookahead trees for one frozen episode set (its tree_keys), as DR3p's
    packed rows (one row per history, shared prefix once). The planners themselves run later on the CPU."""
    global _TOK
    from wf.research.dr3p import episodes as E
    from wf.research.dr3p import lm as PLM
    from wf.research.dr3p import pack as PK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(base)
    rec = E.read(Path(episode_file))
    keys = PLM.tree_keys([s for _, s in E.specs_of(rec)], E.params(gen))
    out = {"keys": keys, "episode_set": E.set_hash(rec), "roles": {}}
    for role in roles:
        rows, fallback = PK.build_rows(_TOK, keys, role)
        if fallback:
            raise RuntimeError(f"{len(fallback)} planner queries failed the shared-prefix token check")
        out["roles"][role] = rows
    return out


def plan_score(model, pad_id, pl: dict, device, out: Path, tok_budget: int = 32768) -> dict:
    """DR3p's per-model cache files ({role}_cache.jsonl.gz: normalised outcome distribution of every tree query)."""
    from wf.research.dr3p import lm as PLM
    from wf.research.dr3p import pack as PK
    from wf.research.w8c import core as C
    model.eval()
    t0, n = time.time(), 0
    d = out / "plan"; d.mkdir(exist_ok=True)
    for role, rows in pl["roles"].items():
        lp = PK.score_rows(model, rows, pad_id, device, "bf16", tok_budget)
        cache = {}
        for i, key in enumerate(pl["keys"]):
            v = np.array([lp[(i, r)] for r in range(len(C.outcomes(key[2])))], dtype=np.float64)
            e = np.exp(v - v.max())
            cache[key] = e / e.sum()
        PLM.write_cache(d / f"{role}_cache.jsonl.gz", cache)
        n += len(lp)
    meta = {"n_keys": len(pl["keys"]), "n_seqs": n, "sec": round(time.time() - t0, 1), "episode_set": pl["episode_set"]}
    B2R.write_json(meta, d / "plan_meta.json", indent=1)
    return meta


CKPT_QUOTA = {"unsettled_per_len": 40, "settled_per_type": 45, "certain": 40}


def ckpt_subset(probes: list) -> list:
    """The fixed probes scored at intermediate steps: 40 unsettled `int` probes per history length, the first 45 settled
    probes of each failure type spread over history lengths with their open twins, and 40 certain successes. Chosen by a
    hash of the probe id, so it does not depend on the file's order or on any score."""
    key = lambda r: hashlib.sha256(r["probe_id"].encode()).hexdigest()     # noqa: E731
    out = []
    for L in range(6):
        out += sorted((r for r in probes if r["set"] == "int" and not r["determined"] and r["hist_len"] == L),
                      key=key)[:CKPT_QUOTA["unsettled_per_len"]]
    twins = {r["pair"]: r for r in probes if r["set"] == "twin"}
    for t in ("retry", "locked", "carried"):
        for L in range(1, 6):
            s = sorted((r for r in probes if r["set"] == "bal" and r["b2_type"] == t and r["hist_len"] == L),
                       key=key)[:CKPT_QUOTA["settled_per_type"] // 5]
            out += s + [twins[r["pair"]] for r in s]
    out += sorted((r for r in probes if r["set"] == "bal" and r["b2_type"] == "certain"), key=key)[:CKPT_QUOTA["certain"]]
    return out


# ------------------------------------------------------------------------------------------------ the job


def job_alive(job: str) -> bool:
    try:
        r = subprocess.run(["squeue", "-h", "-j", str(job), "-o", "%T"], capture_output=True, text=True, timeout=60)
        return bool(r.stdout.strip())
    except Exception:  # noqa: BLE001   (cannot tell: treat as alive, never steal)
        return True


def claim(out: Path, me: str) -> bool:
    if (out / "DONE").exists():
        return False
    out.mkdir(parents=True, exist_ok=True)
    c = out / "CLAIM"
    for _ in range(2):
        try:
            fd = os.open(c, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, me.encode()); os.close(fd)
            return True
        except FileExistsError:
            owner = c.read_text().strip()
            if not owner or owner == me or job_alive(owner):
                return False
            try:
                os.rename(c, out / f"CLAIM_dead_{owner}_{me}")
            except FileNotFoundError:
                return False
    return False


def given_up(out: Path) -> bool:
    """A run that failed in two jobs is not tried again (review M5); the analysis lists it as missing."""
    return len(list(out.glob("FAILED_*"))) >= 2


def fingerprint(model) -> str:
    h = hashlib.sha256()
    for n, p in model.named_parameters():
        if "lora_" in n:
            continue
        v = p.detach().reshape(-1)
        h.update(v[:: max(1, v.numel() // 64)].float().cpu().numpy().tobytes())
    return h.hexdigest()


def one_run(spec, data, model, tok, probe_jobs, args, device, meta0) -> dict:
    out = Path(args.root) / "runs" / spec["id"]
    cfg = dict(spec, model=args.model, commit=args.commit, probes_sha=probe_jobs["sha"], lora_r=LORA_R, bs=BS)
    for f in out.glob("scores_*"):
        f.unlink()
    B2R.write_json(cfg, out / "config.json", indent=1, sort_keys=True)
    if not spec.get("rescore"):  # A saved adapter has no training data in this worker.
        B2R.write_json(data["meta"], out / "train_meta.json", indent=1)
    t0 = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    pad = tok.pad_token_id
    if spec.get("rescore"):      # block F (review minor 9): DR3's stored adapter, re-scored by this scorer; no training
        import peft
        pm = peft.PeftModel.from_pretrained(model, spec["rescore"], is_trainable=False)
        B2R.write_json({"val_loss_per_token": None, "steps": 0, "train_sec": 0.0, "ckpt_score_sec": 0.0,
                        "rescored_adapter": spec["rescore"]}, out / "val.json")
        ts = time.time()
        n = score(pm, pad, probe_jobs["final"], device, out / "scores_final.jsonl", bs=args.score_bs)
        sc_sec = round(time.time() - ts, 1)
        model = pm.unload()
        meta = dict(meta0, end=time.strftime("%Y-%m-%dT%H:%M:%S"), n_score_rows=n, final_score_sec=sc_sec,
                    sec_per_step=None, run_sec=round(time.time() - t0, 1), plan=None, rescore=spec["rescore"],
                    peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None)
        B2R.write_json(meta, out / "run_meta.json", indent=1)
        (out / "DONE").write_text("ok\n")
        return {"sec": time.time() - t0, "model": model}
    pm = attach(model, spec["seed"])

    def on_step(step):
        if step not in spec["ckpts"]:
            return False
        score(pm, pad, probe_jobs["ckpt"], device, out / f"scores_ckpt{step}.jsonl", bs=args.score_bs)
        return True
    tr_sec, ck_sec = train(pm, pad, data["train"], order_rng(spec["arm"], spec["seed"]), spec["steps"], spec["lr"], device,
                           args.micro, out / "train_log.jsonl", on_step)
    vl = val_loss(pm, pad, data["val"], device, args.micro)
    B2R.write_json({"val_loss_per_token": vl, "steps": spec["steps"], "train_sec": tr_sec, "ckpt_score_sec": ck_sec},
                   out / "val.json")
    ts = time.time()
    n = score(pm, pad, probe_jobs["final"], device, out / "scores_final.jsonl", bs=args.score_bs)
    sc_sec = round(time.time() - ts, 1)
    plan = plan_score(pm, pad, data["plan"], device, out, args.plan_tok_budget) if data.get("plan") else None
    if spec["keep"]:
        pm.save_pretrained(out / "adapter_final")
        B2R.keep_bf16(out)
    model = pm.unload()
    meta = dict(meta0, end=time.strftime("%Y-%m-%dT%H:%M:%S"), n_score_rows=n, final_score_sec=sc_sec,
                sec_per_step=round(tr_sec / spec["steps"], 4), run_sec=round(time.time() - t0, 1),
                plan=plan, peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None)
    B2R.write_json(meta, out / "run_meta.json", indent=1)
    (out / "DONE").write_text("ok\n")
    return {"sec": time.time() - t0, "model": model}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--stop-at", type=float, required=True, help="unix time at which the job must have finished")
    ap.add_argument("--micro", type=int, default=64)
    ap.add_argument("--est", type=float, default=600.0, help="first estimate of a 626-step run, seconds")
    ap.add_argument("--max-runs", type=int, default=10_000)
    ap.add_argument("--score-bs", type=int, default=128, help="probe-scoring batch (64 at 14B)")
    ap.add_argument("--plan-tok-budget", type=int, default=32768, help="planner scoring token budget (16384 at 14B)")
    args = ap.parse_args(argv)
    if HR.sh(["git", "rev-parse", "HEAD"]) != args.commit or HR.sh(["git", "status", "--porcelain"]) != "":
        sys.exit("the checkout is not clean at the stated commit")
    specs = [json.loads(l) for l in open(args.runs) if l.strip()]
    bad = PF.problems(specs)
    if bad:
        print("\n".join(f"PREFLIGHT {b}" for b in bad), flush=True)
        sys.exit("pre-flight check failed")
    root, me = Path(args.root), os.environ.get("SLURM_JOB_ID", f"pid{os.getpid()}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok, model = HR.load_model(args.base)
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    fp0 = fingerprint(model)
    files: dict = {}

    def probe_jobs(path, gen, roles):
        k = (path, gen, tuple(roles))
        if k not in files:
            recs = [r for r in map(json.loads, open(path)) if r["gen"] == gen]
            files[k] = {"sha": HR.file_sha(path), "final": encode_probes(tok, recs, roles),
                        "ckpt": encode_probes(tok, ckpt_subset(recs), roles)}
        return files[k]
    meta0 = {"host": platform.node(), "job": me, "commit": args.commit, "micro": args.micro, "torch": torch.__version__,
             "gpu": HR.sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
             "base": args.base, "base_fingerprint": fp0}
    import peft
    import transformers
    meta0.update(transformers=transformers.__version__, peft=peft.__version__)
    per_step, n_done, failed = None, 0, 0
    with cf.ProcessPoolExecutor(2, mp_context=mp.get_context("spawn")) as pool:
        fut: dict = {}

        def ahead(i, k=2):
            j = i
            while k and j < len(specs):
                s = specs[j]
                o = root / "runs" / s["id"]
                if (j not in fut and not s.get("rescore") and not given_up(o) and not (o / "DONE").exists()
                        and not (o / "CLAIM").exists()):
                    fut[j] = pool.submit(prepare, args.base, s["arm"], s["gen"], s["n_train"], s.get("n_val", 1000), s["seed"], s.get("plan"))
                    k -= 1
                j += 1
        for i, s in enumerate(specs):
            if n_done >= args.max_runs:
                break
            out = root / "runs" / s["id"]
            if given_up(out) and not (out / "DONE").exists():
                print(f"SKIP {s['id']}: failed twice before (listed as missing)", flush=True)
                fut.pop(i, None)
                continue
            est = (per_step if per_step else args.est / 626) * s["steps"]
            if args.stop_at - time.time() < 1.15 * est + 60:
                print(f"time budget: {args.stop_at - time.time():.0f} s left, {s['id']} needs {est:.0f}", flush=True)
                break
            if not claim(out, me):
                fut.pop(i, None)
                continue
            ahead(i + 1)
            f = None if s.get("rescore") else (fut.pop(i, None) or pool.submit(
                prepare, args.base, s["arm"], s["gen"], s["n_train"], s.get("n_val", 1000), s["seed"], s.get("plan")))
            r, crashed = None, False
            try:
                r = one_run(s, f.result() if f else None, model, tok, probe_jobs(s["probes"], s["gen"], s["roles"]), args, device,
                            dict(meta0, start=time.strftime("%Y-%m-%dT%H:%M:%S")))
            except Exception as e:  # noqa: BLE001   (one bad run must not lose the others; three stop the job)
                failed += 1
                (out / f"FAILED_{me}").write_text(repr(e)[:2000])
                print(f"FAILED {s['id']}: {e!r}"[:600], flush=True)
                (out / "CLAIM").unlink(missing_ok=True)
                crashed = True
                if failed >= 3 or "out of memory" in repr(e).lower():
                    return 4
            if crashed:      # reload outside the except block, so the failed run's frames are released (review M5)
                r = model = None
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                _, model = HR.load_model(args.base)
                model.to(device)
                for p in model.parameters():
                    p.requires_grad_(False)
                continue
            model = r["model"]
            if s["steps"]:
                per_step = max(per_step or 0.0, r["sec"] / s["steps"])
            n_done += 1
            print(f"DONE {s['id']} {r['sec']:.0f} s", flush=True)
        for x in fut.values():
            x.cancel()
    if fingerprint(model) != fp0:
        print("BASE WEIGHTS CHANGED", flush=True)
        return 5
    print(f"worker finished: {n_done} runs, {failed} failed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
