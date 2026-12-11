"""W8: B's trained world models driving the planner in closed loop (design section 6).

    python -m wf.research.w8.lm_loop --out DIR --runlist FILE --b-runs B_RUNS_DIR --probes PROBES.jsonl \
        [--n-check 300] [--device cuda] [--dtype bf16]

RUNLIST lines: ARM SEED VARIANT N, with N the number of episodes and VARIANT one of
  aligned  the planner queries the model under the episode's task line (as deployed with the task);
  neutral  the planner queries the model under "explore the house" (task-blind deployment);
  cal      aligned, with the model's log-odds recalibrated by a two-parameter logistic map fitted on the run's own
           stored scores of B's `int` probes against the exact interventional probability (a deployable correction).

Per adapter, before any closed loop, a scoring check rescoring a fixed stratified subset of B's LR9 `int` probes
(aligned task line) and comparing with the stored scores (`check.json`). Per variant, the closed loop over the
first N episodes of the run's training seed's episode set (seed 2027 + SEED, the CPU simulation's reference set) writes
`episodes.jsonl`, `prompts.jsonl` (every scored prompt's hash and log-odds) and `DONE`. A variant with DONE is
skipped on rerun (per-unit resume).

The scorer computes what B's `score_probes` computes (`wf/research/house/run.py`): full log-probability of the success
reply minus that of "Nothing happens.", teacher-forced after the action line, bf16 autocast, float32 log-softmax.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from wf.research.house import data as D
from wf.research.w8 import planner as PL
from wf.research.w8.sim import CRN_SEED, PRIMARY

BASE_ID = "allenai/OLMo-2-0425-1B"
CHECK_SEED = 4242
# bf16 logits between 16 and 32 are spaced 0.125 apart, so a score summed over a reply's tokens moves by about 0.1 nats
# with batch padding or GPU type; a wrong adapter, prompt or scorer moves it by nats.
CHECK_TOL = {"median_abs": 0.15, "p95_abs": 0.60, "pearson": 0.995}          # GPU main job
CHECK_TOL_CPU = {"median_abs": 0.25, "p95_abs": 1.00, "pearson": 0.99}       # CPU float32 smoke against bf16 scores


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"ERR {e!r}"


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ scoring


def score_triples(model, tok, triples, device, bs: int = 32, dtype=None):
    """L_full for each (prefix, succ, fail), as B's score_probes computes it."""
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(triples), bs):
            chunk = triples[i:i + bs]
            seqs, cuts = [], []
            for prefix, succ, fail in chunk:
                for cand in (succ, fail):
                    full = prefix + cand
                    enc = tok(full, return_offsets_mapping=True, add_special_tokens=True)
                    first = next(j for j, (s, e) in enumerate(enc["offset_mapping"]) if e > s and s >= len(prefix))
                    seqs.append(enc["input_ids"]); cuts.append(first)
            L = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros_like(ids)
            for k, s in enumerate(seqs):
                ids[k, : len(s)] = torch.tensor(s); att[k, : len(s)] = 1
            ids, att = ids.to(device), att.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda" and dtype == "bf16")):
                logits = model(input_ids=ids, attention_mask=att).logits
            lp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
            tok_lp = lp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)          # log p(token j+1 | tokens <= j)
            mask = torch.zeros_like(tok_lp)
            for k, s in enumerate(seqs):
                mask[k, cuts[k] - 1:len(s) - 1] = 1.0                             # the reply tokens only
            tot = (tok_lp * mask).sum(-1).tolist()
            out.extend(tot[2 * c] - tot[2 * c + 1] for c in range(len(chunk)))
    return out


# ------------------------------------------------------------------------------------------------ check and calibration


def check_probes(probes: list, n: int) -> list:
    """A fixed stratified subset of the LR9 `int` probes: n/4 per stratum, chosen by a fixed seed."""
    rng = np.random.default_rng(CHECK_SEED)
    out = []
    for stratum in ("settled", "low", "mid", "high"):
        pool = sorted([p for p in probes if p["set"] == "int" and p["gen"] == "LR9" and p.get("stratum") == stratum],
                      key=lambda p: p["probe_id"])
        idx = rng.choice(len(pool), size=min(n // 4, len(pool)), replace=False)
        out.extend(pool[i] for i in sorted(idx))
    return out


def stored_scores(path: Path) -> dict:
    """probe_id -> L_full of the stored aligned-task, untagged score row."""
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r["role"] == "aligned" and r["tag_mode"] == "none":
            out[r["probe_id"]] = r["L_full"]
    return out


def agreement(new: list, old: list, tol: dict) -> dict:
    d = np.abs(np.array(new) - np.array(old))
    r = float(np.corrcoef(new, old)[0, 1]) if len(new) > 2 else float("nan")
    m = {"n": len(new), "median_abs": float(np.median(d)), "p95_abs": float(np.quantile(d, 0.95)),
         "max_abs": float(d.max()), "pearson": r, "tol": tol}
    m["pass"] = bool(m["median_abs"] <= tol["median_abs"] and m["p95_abs"] <= tol["p95_abs"] and r >= tol["pearson"])
    return m


def fit_platt(L: np.ndarray, target: np.ndarray, iters: int = 200) -> tuple[float, float]:
    """Minimise the mean cross-entropy of sigmoid(a L + b) against soft targets (Newton's method on two
    parameters, small ridge for stability)."""
    a, b = 1.0, 0.0
    X = np.stack([L, np.ones_like(L)], 1)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(a * L + b)))
        g = X.T @ (p - target) / len(L)
        Hm = (X * (p * (1 - p))[:, None]).T @ X / len(L) + 1e-6 * np.eye(2)
        step = np.linalg.solve(Hm, g)
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-10:
            break
    return float(a), float(b)


def calibration_params(probes: list, stored: dict) -> dict:
    rows = [(stored[p["probe_id"]], p["cues"]["aligned"]["ref"]["int"]) for p in probes
            if p["set"] == "int" and p["gen"] == "LR9" and p["probe_id"] in stored]
    L = np.array([r[0] for r in rows]); t = np.array([r[1] for r in rows])
    a, b = fit_platt(L, t)
    return {"a": a, "b": b, "n": len(rows)}


# ------------------------------------------------------------------------------------------------ closed loop


def lm_batch_predict(model, tok, device, dtype, role: str, transform, log: list, bs: int):
    def f(states):
        trip = []
        for st in states:
            for q in st.queries():
                trip.append(PL.query_prompt(st, q, role))
        uniq = {}
        for t in trip:
            uniq.setdefault(t[0], t)
        keys = list(uniq)
        Ls = score_triples(model, tok, [uniq[k] for k in keys], device, bs=bs, dtype=dtype)
        Lmap = dict(zip(keys, Ls))
        for k, Lv in zip(keys, Ls):
            log.append({"h": sha(k), "L": Lv})
        out = []
        for st in states:
            Lv = np.array([Lmap[PL.query_prompt(st, q, role)[0]] for q in st.queries()])
            out.append(PL.sigmoid(transform(Lv)))
        return out
    return f


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runlist", required=True)
    ap.add_argument("--b-runs", required=True, help="B's runs/OLMo-2-0425-1B/LR9 directory")
    ap.add_argument("--probes", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--n-check", type=int, default=300)
    ap.add_argument("--adapter-sha", required=True, help="expected SHA-256 of every adapter (archive manifest)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args(argv)

    import torch
    from peft import PeftModel
    from wf.research.house.run import load_model

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    tol = CHECK_TOL if a.device == "cuda" else CHECK_TOL_CPU
    meta = {"argv": sys.argv, "host": platform.node(), "start": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_commit": sh(["git", "rev-parse", "HEAD"]), "git_dirty": sh(["git", "status", "--porcelain"]) != "",
            "gpu": sh(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]),
            "torch": torch.__version__, "python": sys.version, "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "base": a.base, "base_id": BASE_ID, "primary": PRIMARY, "crn_seed": CRN_SEED,
            "runlist": open(a.runlist).read()}
    try:
        import transformers, peft  # noqa: E401
        meta["transformers"] = transformers.__version__; meta["peft"] = peft.__version__
    except Exception:  # noqa: BLE001
        pass
    print(json.dumps(meta), flush=True)

    probes = [json.loads(l) for l in open(a.probes)]
    probes = [p for p in probes if p["gen"] == "LR9"]
    chk = check_probes(probes, a.n_check)
    params = PL.Params(**PRIMARY)

    want = {l.split()[1]: l.split()[0] for l in open(a.adapter_sha)}
    lines = [l.split() for l in open(a.runlist) if l.strip() and not l.startswith("#")]
    tok, base = load_model(a.base, dtype=torch.bfloat16 if a.dtype == "bf16" else torch.float32)
    base.to(device); base.eval()
    model = None
    loaded = None
    for arm, seed, variant, n_ep in lines:
        rdir = Path(a.b_runs) / arm / f"seed{seed}"
        odir = out / arm / f"seed{seed}"
        vdir = odir / variant
        if (vdir / "DONE").exists():
            print(f"skip {vdir}", flush=True); continue
        vdir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        adapter = rdir / "adapter_final"
        if not (adapter / "adapter_config.json").exists():
            json.dump({"error": f"adapter missing: {adapter}"}, open(vdir / "ERROR.json", "w"))
            print(f"MISSING adapter {adapter}", flush=True); continue
        got = hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
        if got != want.get(f"{arm}/seed{seed}"):
            json.dump({"error": f"adapter hash {got} differs from the archive's"}, open(vdir / "ERROR.json", "w"))
            print(f"HASH MISMATCH {adapter}", flush=True); continue
        name = f"{arm}_s{seed}"
        if loaded != name:
            if model is None:
                model = PeftModel.from_pretrained(base, adapter, adapter_name=name)
            else:
                model.load_adapter(str(adapter), adapter_name=name)
                model.set_adapter(name)
                if loaded is not None:
                    model.delete_adapter(loaded)
            model.to(device); model.eval()
            loaded = name
        stored = stored_scores(rdir / "scores_final.jsonl")
        cpath = odir / "check.json"
        if not cpath.exists():
            trip = [D.probe_prompt(p, "aligned") for p in chk]
            Ls = score_triples(model, tok, trip, device, bs=a.bs, dtype=a.dtype)
            m = agreement(Ls, [stored[p["probe_id"]] for p in chk], tol)
            m["probe_ids_sha"] = sha(",".join(p["probe_id"] for p in chk))
            m["adapter_sha"] = got
            json.dump(m, open(cpath, "w"), indent=1)
            print(f"check {name}: {m}", flush=True)
        if variant == "cal":
            cal = calibration_params(probes, stored)
            json.dump(cal, open(vdir / "calibration.json", "w"))
            transform = lambda L, c=cal: c["a"] * L + c["b"]  # noqa: E731
            role = "aligned"
        else:
            transform = lambda L: L  # noqa: E731
            role = variant
        assert role in ("aligned", "neutral")
        specs = PL.make_specs(params, CRN_SEED + int(seed), int(n_ep))
        plog: list = []
        recs = PL.run_lockstep(specs, params, lm_batch_predict(model, tok, device, a.dtype, role, transform, plog,
                                                                a.bs))
        tmp = vdir / "episodes.jsonl.tmp"
        with open(tmp, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        os.replace(tmp, vdir / "episodes.jsonl")
        with open(vdir / "prompts.jsonl", "w") as f:
            for r in plog:
                f.write(json.dumps(r) + "\n")
        json.dump({"arm": arm, "seed": int(seed), "variant": variant, "n_episodes": len(recs), "sec": round(time.time() - t0, 1),
                   "n_prompts": len(plog), "success": float(np.mean([r["success"] for r in recs])),
                   **{k: meta[k] for k in ("git_commit", "git_dirty", "gpu", "slurm_job")}},
                  open(vdir / "run_meta.json", "w"), indent=1)
        (vdir / "DONE").write_text("ok\n")
        print(f"done {vdir} in {time.time() - t0:.0f}s, {len(plog)} prompts", flush=True)
    meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    json.dump(meta, open(out / f"job_meta_{os.environ.get('SLURM_JOB_ID', 'local')}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
