"""W8: B's trained world models driving the planner in closed loop (design section 6).

    python -m wf.research.w8.lm_loop --out DIR --runlist FILE --b-runs B_RUNS_DIR --probes PROBES.jsonl \
        [--n-check 300] [--device cuda] [--dtype bf16]

RUNLIST lines: ARM SEED VARIANT N, with N the number of episodes and VARIANT one of
  aligned   the planner queries the model under the episode's task line;
  neutral   the planner queries the model under "explore the house" (without the task line);
  noprefix  as aligned, on episodes without the forced prefix (the secondary configuration);
  cal       as aligned, with the log-odds passed through a two-parameter logistic map fitted on the run's own stored
            scores of B's `int` probes against the exact probability (a diagnostic: it needs the exact answers).

Per adapter, before any closed loop, a scoring check rescoring a fixed stratified subset of B's LR9 `int` probes
(aligned task line) and comparing with the stored scores (`check.json`). Per variant, the closed loop over the
first N episodes of the run's training seed's episode set (seed 2027 + SEED, the CPU simulation's reference set) writes
`episodes.jsonl`, `prompts.jsonl` (every scored prompt's hash and log-odds) and `DONE`. A variant whose DONE names the
same commit and episode count is skipped on rerun (per-unit resume). A run that fails writes ERROR.json and the next
one starts.

The scorer computes what B's `score_probes` computes (`wf/research/house/run.py`): full log-probability of the success
reply minus that of "Nothing happens.", teacher-forced after the action line, bf16 autocast, float32 log-softmax.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from wf.research.house import data as D
from wf.research.w8 import planner as PL
from wf.research.w8.sim import CRN_SEED, PRIMARY, git_head

BASE_ID = "allenai/OLMo-2-0425-1B"
CHECK_SEED = 4242
# Reduced-precision noise: changing GPU type or batch shape moves a score by 0.07 to 0.39 nats on average in this
# project's models (notes/numerical_sensitivity.md); a wrong adapter, prompt or role moves it by nats.
CHECK_TOL = {"median_abs": 0.25, "p95_abs": 1.00, "pearson": 0.99, "abs_mean": 0.15}
PLANNER_CONFIG = {"noprefix": dict(PRIMARY, L0=0)}                              # other variants: PRIMARY


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"ERR {e!r}"


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ scoring


def score_triples(model, tok, triples, device, bs: int = 64, dtype=None):
    """For each (prefix, succ, fail): log p(succ | prefix) - log p(fail | prefix), as B's score_probes computes it
    (same tokens, same reply positions, float32 log-softmax). Only the positions that predict reply tokens are passed
    through the output layer. Sequences are batched in order of length."""
    import torch
    seqs, cuts = [], []
    texts = [prefix + cand for prefix, succ, fail in triples for cand in (succ, fail)]
    plens = [len(prefix) for prefix, _, _ in triples for _ in (0, 1)]
    for i in range(0, len(texts), 4096):
        enc = tok(texts[i:i + 4096], return_offsets_mapping=True, add_special_tokens=True)
        for ids, offs, n in zip(enc["input_ids"], enc["offset_mapping"], plens[i:i + 4096]):
            seqs.append(ids)
            cuts.append(next(j for j, (s, e) in enumerate(offs) if e > s and s >= n))
    score = [0.0] * len(seqs)
    order = sorted(range(len(seqs)), key=lambda k: len(seqs[k]))
    with torch.no_grad():
        for i in range(0, len(order), 2 * bs):
            idx = order[i:i + 2 * bs]
            L = max(len(seqs[k]) for k in idx)
            first = min(cuts[k] for k in idx) - 1                             # the earliest predicting position
            ids = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros_like(ids)
            mask = torch.zeros((len(idx), L - 1 - first))
            for r, k in enumerate(idx):
                n = len(seqs[k])
                ids[r, :n] = torch.tensor(seqs[k]); att[r, :n] = 1
                mask[r, cuts[k] - 1 - first:n - 1 - first] = 1.0              # the reply tokens only
            ids, att, mask = ids.to(device), att.to(device), mask.to(device)
            keep = torch.arange(first, L - 1, device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda" and dtype == "bf16")):
                logits = model(input_ids=ids, attention_mask=att, logits_to_keep=keep).logits
            assert logits.shape[1] == len(keep), "the model ignored logits_to_keep"
            lp = torch.log_softmax(logits.float(), dim=-1)
            tok_lp = lp.gather(-1, ids[:, first + 1:].unsqueeze(-1)).squeeze(-1)   # log p(token j+1 | tokens <= j)
            for k, v in zip(idx, (tok_lp * mask).sum(-1).tolist()):
                score[k] = v
    return [score[2 * c] - score[2 * c + 1] for c in range(len(triples))]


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
    m["mean"] = float(np.mean(np.array(new) - np.array(old)))
    m["pass"] = bool(m["median_abs"] <= tol["median_abs"] and m["p95_abs"] <= tol["p95_abs"] and
                     r >= tol["pearson"] and abs(m["mean"]) <= tol["abs_mean"])
    return m


def fit_platt(L, target) -> tuple[float, float]:
    """The (a, b) minimising the mean cross-entropy of sigmoid(a L + b) against soft targets. Raises if the optimiser
    does not converge or the slope is not positive (a negative slope would reverse the model's ranking)."""
    from scipy.optimize import minimize
    L, t = np.asarray(L, float), np.asarray(target, float)

    def f(x):
        z = x[0] * L + x[1]
        p = 1 / (1 + np.exp(-np.clip(z, -500, 500)))
        return float(np.mean(np.logaddexp(0, z) - t * z)), np.array([np.mean((p - t) * L), np.mean(p - t)])

    res = minimize(f, np.zeros(2), jac=True, method="BFGS", options={"gtol": 1e-8, "maxiter": 1000})
    a, b = float(res.x[0]), float(res.x[1])
    if np.abs(f(res.x)[1]).max() > 1e-4 or not a > 0:
        raise RuntimeError(f"recalibration did not converge: a={a}, b={b}, {res.message}")
    return a, b


def calibration_params(probes: list, stored: dict) -> dict:
    rows = [(stored[p["probe_id"]], p["cues"]["aligned"]["ref"]["int"]) for p in probes
            if p["set"] == "int" and p["gen"] == "LR9" and p["probe_id"] in stored]
    L = np.array([r[0] for r in rows]); t = np.array([r[1] for r in rows])
    a, b = fit_platt(L, t)
    return {"a": a, "b": b, "n": len(rows)}


# ------------------------------------------------------------------------------------------------ closed loop


def lm_batch_predict(model, tok, device, dtype, role: str, transform, log: list, bs: int):
    def f(states):
        uniq: dict = {}
        keys = []
        for st in states:
            row = []
            for q in st.queries():
                t = PL.query_prompt(st, q, role)
                uniq.setdefault(t[0], t)
                row.append(t[0])
            keys.append(row)
        prompts = list(uniq)
        scored = dict(zip(prompts, score_triples(model, tok, [uniq[k] for k in prompts], device, bs=bs, dtype=dtype)))
        log.extend({"h": sha(k), "L": v} for k, v in scored.items())
        return [PL.sigmoid(transform(np.array([scored[k] for k in row]))) for row in keys]
    return f


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    json.dump(obj, open(tmp, "w"), indent=1)
    os.replace(tmp, path)


def write_jsonl(path: Path, rows: list) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def read_json(path: Path):
    try:
        return json.load(open(path))
    except Exception:  # noqa: BLE001  (absent or torn)
        return None


def read_runlist(path) -> list:
    out = []
    for l in open(path):
        if l.strip() and not l.startswith("#"):
            arm, seed, variant, n = l.split()
            assert variant in ("aligned", "neutral", "cal", "noprefix"), l
            out.append((arm, int(seed), variant, int(n)))
    return out


def adapter_hashes(path) -> dict:
    return {l.split()[1]: l.split()[0] for l in open(path)}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Runner:
    def __init__(self, a, device, tok, base):
        self.a, self.device, self.tok, self.base = a, device, tok, base
        self.out, self.commit = Path(a.out), git_head()
        probes = [json.loads(l) for l in open(a.probes)]
        self.probes = [p for p in probes if p["gen"] == "LR9"]
        self.chk = check_probes(self.probes, a.n_check)
        self.want = adapter_hashes(a.adapter_sha)
        self.model, self.loaded = None, None

    def load(self, arm: str, seed: int):
        from peft import PeftModel
        name = f"{arm}_s{seed}"
        if self.loaded == name:
            return
        adapter = Path(self.a.b_runs) / arm / f"seed{seed}" / "adapter_final"
        got = file_sha256(adapter / "adapter_model.safetensors")
        if got != self.want.get(f"{arm}/seed{seed}"):
            raise RuntimeError(f"adapter hash {got} differs from the archive's")
        if self.model is None:
            self.model = PeftModel.from_pretrained(self.base, str(adapter), adapter_name=name)
        else:
            self.loaded = None
            if name in self.model.peft_config:                 # left by a failed load: never trust it
                self.model.delete_adapter(name)
            self.model.load_adapter(str(adapter), adapter_name=name)
            self.model.set_adapter(name)
            for other in [x for x in self.model.peft_config if x != name]:
                self.model.delete_adapter(other)
        self.model.to(self.device)
        self.model.eval()
        self.loaded = name

    def check(self, arm: str, seed: int, stored: dict) -> None:
        path = self.out / arm / f"seed{seed}" / "check.json"
        old = read_json(path)
        if old and old.get("commit") == self.commit:
            return
        Ls = score_triples(self.model, self.tok, [D.probe_prompt(p, "aligned") for p in self.chk], self.device,
                           bs=self.a.bs, dtype=self.a.dtype)
        m = agreement(Ls, [stored[p["probe_id"]] for p in self.chk], CHECK_TOL)
        m.update({"commit": self.commit, "adapter_sha256": self.want[f"{arm}/seed{seed}"]})
        write_json(path, m)
        print(f"check {arm} {seed}: {m}", flush=True)

    def run(self, arm: str, seed: int, variant: str, n: int, meta: dict) -> None:
        vdir = self.out / arm / f"seed{seed}" / variant
        done = read_json(vdir / "DONE")
        if done == {"commit": self.commit, "n": n}:
            print(f"skip {vdir}", flush=True)
            return
        vdir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        try:
            self.load(arm, seed)
            stored = stored_scores(Path(self.a.b_runs) / arm / f"seed{seed}" / "scores_final.jsonl")
            self.check(arm, seed, stored)
            a_, b_ = 1.0, 0.0
            if variant == "cal":
                cal = calibration_params(self.probes, stored)
                write_json(vdir / "calibration.json", cal)
                a_, b_ = cal["a"], cal["b"]
            params = PL.Params(**PLANNER_CONFIG.get(variant, PRIMARY))
            specs = PL.make_specs(params, CRN_SEED + seed, n)
            plog: list = []
            predict = lm_batch_predict(self.model, self.tok, self.device, self.a.dtype,
                                       "neutral" if variant == "neutral" else "aligned",
                                       lambda L: a_ * L + b_, plog, self.a.bs)
            recs = PL.run_lockstep(specs, params, predict)
            write_jsonl(vdir / "episodes.jsonl", recs)
            write_jsonl(vdir / "prompts.jsonl", plog)
            sec = time.time() - t0
            write_json(vdir / "run_meta.json", {"arm": arm, "seed": seed, "variant": variant, "n_episodes": len(recs),
                                                "sec": round(sec, 1), "n_prompts": len(plog), **meta})
            write_json(vdir / "DONE", {"commit": self.commit, "n": n})
            (vdir / "ERROR.json").unlink(missing_ok=True)
            print(f"done {vdir} in {sec:.0f}s, {len(plog)} prompts, {2 * len(plog) / sec:.0f} sequences/s", flush=True)
        except Exception as e:  # noqa: BLE001  (one bad run must not cost the rest)
            write_json(vdir / "ERROR.json", {"error": repr(e), "trace": traceback.format_exc(), "commit": self.commit})
            print(f"ERROR {vdir}: {e!r}", flush=True)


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
    ap.add_argument("--bs", type=int, default=64)
    a = ap.parse_args(argv)

    import peft
    import torch
    import transformers
    from wf.research.house.run import load_model

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    lines = read_runlist(a.runlist)
    meta = {"git_commit": git_head(), "git_dirty": sh(["git", "status", "--porcelain"]) != "",
            "host": platform.node(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "gpu": sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
            "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
            "python": sys.version, "base": a.base, "base_id": BASE_ID, "device": a.device, "dtype": a.dtype,
            "probes_sha256": file_sha256(Path(a.probes)), "crn_seed": CRN_SEED}
    job = {**meta, "argv": sys.argv, "primary": PRIMARY, "runlist": lines, "start": time.strftime("%Y-%m-%dT%H:%M:%S")}
    jpath = out / f"job_meta_{meta['slurm_job'] or 'local'}.json"
    write_json(jpath, job)
    print(json.dumps(job), flush=True)
    device = torch.device(a.device)
    tok, base = load_model(a.base, dtype=torch.bfloat16 if a.dtype == "bf16" else torch.float32)
    base.to(device)
    r = Runner(a, device, tok, base)
    for arm, seed, variant, n in lines:
        r.run(arm, seed, variant, n, meta)
    write_json(jpath, {**job, "end": time.strftime("%Y-%m-%dT%H:%M:%S")})


if __name__ == "__main__":
    main()
