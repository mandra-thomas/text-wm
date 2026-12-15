"""ES-v3 CPU test on the W6 from-scratch platform (notes/research/ESv3_design.md section 15: readings fixed before
running). One process, runs in sequence, each run's results saved as it finishes (a rerun resumes).

    /opt/miniconda3/envs/torch311/bin/python scripts/research/ESv3_cpu_test.py [results_dir] [out.json]
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from wf.research.esv3 import cpu as C  # noqa: E402
from wf.research.w6.model import TinyGPT  # noqa: E402

N_TRAIN, N_VAL, BS, LR, STEPS = 100_000, 5_000, 64, 1e-3, 2000
CONFIG = (2, 64, 4)                                          # W6 "s" (section 15 amendment: laptop throughput)
RUNS = ([("null", s, STEPS) for s in range(1800, 1808)] + [("CHsym", s, STEPS) for s in range(1800, 1808)]
        + [("CS", s, STEPS) for s in range(1800, 1804)] + [("CHasym", s, STEPS) for s in range(1800, 1804)]
        + [("takefree", s, STEPS) for s in (1800, 1801)] + [("null", s, 2 * STEPS) for s in (1800, 1801)])
OBS_POS = (3, 5, 7, 9, 11, 13)


def batch_loss(model, ids, tpos, tgt, take_on=True):
    logits = model(ids)
    lp = torch.log_softmax(logits[:, :-1].float(), -1)
    tok = ids[:, 1:]
    mask = torch.zeros_like(tok, dtype=torch.float32)
    for p in OBS_POS:
        mask[:, p - 1] = 1.0
    has_take = tpos >= 0
    mask[has_take, 12] = 0.0                                 # the take reply is not cross-entropy-supervised
    ce = -(lp.gather(-1, tok.unsqueeze(-1)).squeeze(-1) * mask).sum() / mask.sum()
    if not take_on or not bool(has_take.any()):
        return ce, ce.detach(), torch.tensor(0.0)
    lg = logits[has_take, 12].float()
    d = lg[:, C.OK] - lg[:, C.FAIL]
    p = tgt[has_take]
    open_ = (p > 0) & (p < 1)
    lt = torch.zeros_like(d)
    lt[open_] = 0.5 * (d[open_] - torch.log(p[open_] / (1 - p[open_]))) ** 2
    lt[p == 0] = 0.5 * torch.clamp(d[p == 0] - C.B_SETTLED, min=0) ** 2
    lt[p == 1] = 0.5 * torch.clamp(C.U_SETTLED - d[p == 1], min=0) ** 2
    tl = lt.mean()
    return ce + tl, ce.detach(), tl.detach()


@torch.no_grad()
def obs_val_loss(model, ids, tpos):
    model.eval()
    tot = n = 0.0
    for i in range(0, len(ids), 1000):
        x = ids[i:i + 1000]
        lp = torch.log_softmax(model(x)[:, :-1].float(), -1).gather(-1, x[:, 1:].unsqueeze(-1)).squeeze(-1)
        m = torch.zeros_like(lp)
        for p in OBS_POS:
            m[:, p - 1] = 1.0
        m[tpos[i:i + 1000] >= 0, 12] = 0.0
        tot += float(-(lp * m).sum()); n += float(m.sum())
    model.train()
    return tot / n


@torch.no_grad()
def score(model, plist):
    model.eval()
    x = torch.tensor([p[2] for p in plist])
    lg = model(x)[:, -1].float()
    model.train()
    return (lg[:, C.OK] - lg[:, C.FAIL]).tolist()


def one_run(arm, seed, steps):
    t0 = time.time()
    ids, tpos, tgt = C.episodes("null" if arm == "takefree" else arm, N_TRAIN, seed)
    vids, vtpos, _ = C.episodes("null", N_VAL, 10_000 + seed)
    ids, tpos, tgt = torch.tensor(ids), torch.tensor(tpos), torch.tensor(tgt, dtype=torch.float32)
    vids, vtpos = torch.tensor(vids), torch.tensor(vtpos)
    gen_sec = time.time() - t0
    torch.manual_seed(seed)
    model = TinyGPT(C.VOCAB, *CONFIG, C.SEQ_LEN)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.98), weight_decay=0.0)
    warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    rng = np.random.default_rng([seed, 5])
    perm, pos = rng.permutation(len(ids)), 0
    shares = []
    for step in range(steps):
        if pos + BS > len(perm):
            perm, pos = rng.permutation(len(ids)), 0
        j = torch.tensor(perm[pos:pos + BS]); pos += BS
        loss, ce, tl = batch_loss(model, ids[j], tpos[j], tgt[j], take_on=arm != "takefree")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if step % 200 == 0 or step == steps - 1:
            shares.append({"step": step, "ce": float(ce), "take": float(tl)})
    plist = C.probes(seed)
    cv = C.cell_values(score(model, plist), plist)
    return {"arm": arm, "seed": seed, "steps": steps, "cells": cv, "est": C.estimands(cv),
            "obs_val_loss": obs_val_loss(model, vids, vtpos), "loss_trace": shares,
            "takes_in_data": int((tpos >= 0).sum()), "settled_aligned_takes": None,
            "sec": round(time.time() - t0, 1), "gen_sec": round(gen_sec, 1)}


def tstats(x):
    x = np.asarray([v for v in x if v is not None], float)
    n = len(x)
    if n < 2:
        return {"n": n, "mean": float(x.mean()) if n else None}
    from wf.research.esv2.analysis import t_ppf, t_sf2
    m, se = float(x.mean()), float(x.std(ddof=1) / math.sqrt(n))
    q90, q95 = t_ppf(0.95, n - 1), t_ppf(0.975, n - 1)
    return {"n": n, "mean": m, "se": se, "ci90": [m - q90 * se, m + q90 * se], "ci95": [m - q95 * se, m + q95 * se],
            "p": t_sf2(m / se, n - 1) if se > 0 else 1.0}


def readings(res):
    get = lambda arm, steps=STEPS: [r for r in res if r["arm"] == arm and r["steps"] == steps]
    out = {}
    nul = get("null")
    sl = [r["est"]["slope_all"] for r in nul]; sd_ = [r["est"]["slope_deep"] for r in nul]
    out["T1"] = {"slope_mean": float(np.mean(sl)), "slope_sd": float(np.std(sl, ddof=1)), "slope_deep_mean": float(np.mean(sd_)),
                 "pass": bool(0.8 <= np.mean(sl) <= 1.2 and np.std(sl, ddof=1) <= 0.2 and np.mean(sd_) >= 0.7)}
    g = {r["arm"] + str(r["seed"]): r["est"]["G_shallow"] for r in get("CS") + get("CHsym")}
    out["T2"] = {"G_shallow": g, "pass": bool(min(g.values()) >= 1.04)}
    t3 = {}
    for rt in C.ROUTES:
        long_ = {r["seed"]: r["est"]["routes"][rt]["R"] for r in get("null", 2 * STEPS)}
        short = {r["seed"]: r["est"]["routes"][rt]["R"] for r in nul if r["seed"] in long_}
        diff = float(np.mean([long_[s] - short[s] for s in long_]))
        share = float(np.mean([r["est"]["routes"][rt]["inside"] for r in nul]))
        t3[rt] = {"R_8000_minus_4000": diff, "inside_share_null": share, "ok": bool(abs(diff) <= 1.0 and share >= 0.8)}
    out["T3"] = {"routes": t3, "pass": bool(all(v["ok"] for v in t3.values()))}
    chs = get("CHsym")
    t4 = {}
    for rt in C.ROUTES:
        st = tstats([r["est"]["routes"][rt]["D"] for r in chs])
        st["gap_mean"] = float(np.mean([r["est"]["routes"][rt]["gap"] for r in chs]))
        st["inside_share"] = float(np.mean([r["est"]["routes"][rt]["inside"] for r in chs]))
        st["no_difference"] = bool(st["n"] >= 2 and -0.5 < st["ci90"][0] and st["ci90"][1] < 0.5)
        st["difference"] = bool(st["n"] >= 2 and st["p"] <= 0.05)
        t4[rt] = st
    avg = tstats([np.mean([r["est"]["routes"][rt]["D"] for rt in C.ROUTES if r["est"]["routes"][rt]["D"] is not None])
                  for r in chs])
    avg["no_difference"] = bool(-0.5 < avg["ci90"][0] and avg["ci90"][1] < 0.5)
    out["T4"] = {"routes": t4, "average": avg,
                 "pass": bool(all(v["no_difference"] and not v["difference"] for v in t4.values()) and avg["no_difference"])}
    tf = {r["seed"]: r["obs_val_loss"] for r in get("takefree")}
    nl = {r["seed"]: r["obs_val_loss"] for r in nul if r["seed"] in tf}
    rel = float(np.mean([(nl[s] - tf[s]) / tf[s] for s in tf]))
    out["T6"] = {"null_minus_takefree_relative": rel, "null": nl, "takefree": tf, "pass": bool(rel <= 0.10)}
    t5 = {}
    for arm in ("CS", "CHasym"):
        t5[arm] = {rt: tstats([r["est"]["routes"][rt]["D"] for r in get(arm)]) for rt in C.ROUTES}
    cs = {r["seed"]: r["est"]["G_deep"] for r in get("CS")}
    t5["H_CS_minus_CHsym_deep"] = tstats([cs[r["seed"]] - r["est"]["G_deep"] for r in chs if r["seed"] in cs])
    out["T5_exploratory"] = t5
    out["decision"] = ("T1-T4 and T6 pass" if all(out[k]["pass"] for k in ("T1", "T2", "T3", "T4", "T6"))
                       else "at least one of T1-T4, T6 fails: revise on CPU, nothing proposed for GPU")
    return out


def main():
    rd = Path(sys.argv[1] if len(sys.argv) > 1 else "/private/tmp/claude-501/s/713173697456/scratchpad/esv3_cpu")
    outp = sys.argv[2] if len(sys.argv) > 2 else "notes/research/ESv3_cpu_test.json"
    rd.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("ESV3_THREADS", "4")))
    res = []
    for arm, seed, steps in RUNS:
        f = rd / f"{arm}_s{seed}_n{steps}.json"
        if f.exists():
            res.append(json.load(open(f))); continue
        r = one_run(arm, seed, steps)
        tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(r)); os.replace(tmp, f)
        res.append(r)
        e = r["est"]
        print(f"{arm} {seed} {steps}: slope {e['slope_all']:.2f} G_sh {e['G_shallow']:.2f} G_deep {e['G_deep']:.2f} "
              + " ".join(f"{k}:R{v['R']:.1f},G{v['G']:.2f},D{v['D'] if v['D'] is None else round(v['D'], 2)}"
                         for k, v in e["routes"].items()) + f" ({r['sec']}s)", flush=True)
    out = {"readings": readings(res), "config": {"N_TRAIN": N_TRAIN, "BS": BS, "LR": LR, "STEPS": STEPS,
                                                 "model": CONFIG, "torch": torch.__version__},
           "runs": [{k: r[k] for k in ("arm", "seed", "steps", "est", "obs_val_loss", "takes_in_data", "sec")} for r in res]}
    json.dump(out, open(outp, "w"), indent=1)
    print(json.dumps(out["readings"], indent=1, default=str))


if __name__ == "__main__":
    main()
