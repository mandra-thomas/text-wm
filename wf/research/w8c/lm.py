"""W8c on OLMo 2 1B: B2's privileged (P) and replayed (PR) LoRA models, generator LR9, seeds 3 to 14, as world models
for both planners (notes/research/W8c_design.md, sections 4 to 6). GPU.

    python -m wf.research.w8c.lm --out DIR --runlist FILE --b2-runs B2_LR9_DIR --probes PROBES --base BASE \
        --adapter-sha FILE [--n-voi 500] [--n-w8 1000] [--device cuda] [--dtype bf16] [--bs 128] [--stop-at UNIX]

RUNLIST lines: ARM SEED CONFIG, CONFIG one of
  w8   W8's frozen configuration (three forced steps, three planner steps, two takes): the threshold planner, with and
       without the task line, then the calibrated view (exploratory);
  voi  the paired configuration (three forced steps, two planner steps, one take): the value-of-information planner and
       the threshold planner on the same episodes and the same cached scores, with and without the task line, then
       the calibrated view.
Before a model's first unit: its adapter's SHA-256 against the manifest; the scoring check (300 of B2's LR9 `int`
probes rescored against B2's stored scores, W8's tolerance); the observation check (looks and checks on 240 fixed
histories under the neutral line, against the exact distributions; competence of the observation model, not a gate).

The language model is asked about an action with B's prompt (the task line, the history, "> <action>") and scored on
every possible reply: two for a take (B's success reply and "Nothing happens."), two for a check, four for a look. Each
reply's log-probability is summed over its tokens, teacher-forced, in float32 log-softmax (B's score_probes); the
distribution over replies is their softmax. For a take this is W8's sigmoid of the log-odds L_full.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from wf.research.house import data as D
from wf.research.house import world as W
from wf.research.w8 import lm_loop as W8LM
from wf.research.w8 import planner as PL
from wf.research.w8c import core as C
from wf.research.w8c.sym import EPISODE_BASE, write_jsonl_gz

BASE_ID = "allenai/OLMo-2-0425-1B"
DECOMPOSE_MODES = C.HYBRID_MODES
OBS_CHECK_SEED, OBS_CHECK_N = 5151, 240


def prompt(goal: int, hist: tuple, a: tuple, role: str) -> tuple[str, list]:
    """(prefix, replies in outcomes(a) order): B's rendering, identical to W8's query_prompt for takes (test)."""
    text, _ = D.render(W.task_text(C.task_line(goal, role)), list(hist))
    return text + f"> {W.action_text(a)}\n", [W.obs_text(a, o) + "\n" for o in C.outcomes(a)]


def score_pairs(model, tok, pairs: list, device, bs: int = 128, dtype=None) -> list:
    """log p(reply | prefix) for each (prefix, reply), summed over the reply's tokens: W8's score_triples, returning
    each sequence's score instead of a difference (same tokenisation, cut, ordering by length and output positions)."""
    import torch
    seqs, cuts = [], []
    texts = [p + r for p, r in pairs]
    plens = [len(p) for p, _ in pairs]
    for i in range(0, len(texts), 4096):
        enc = tok(texts[i:i + 4096], return_offsets_mapping=True, add_special_tokens=True)
        for ids, offs, n in zip(enc["input_ids"], enc["offset_mapping"], plens[i:i + 4096]):
            seqs.append(ids)
            cuts.append(next(j for j, (s, e) in enumerate(offs) if e > s and s >= n))
    score = [0.0] * len(seqs)
    order = sorted(range(len(seqs)), key=lambda k: len(seqs[k]))
    with torch.no_grad():
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            L = max(len(seqs[k]) for k in idx)
            first = min(cuts[k] for k in idx) - 1
            ids = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros_like(ids)
            mask = torch.zeros((len(idx), L - 1 - first))
            for r, k in enumerate(idx):
                n = len(seqs[k])
                ids[r, :n] = torch.tensor(seqs[k]); att[r, :n] = 1
                mask[r, cuts[k] - 1 - first:n - 1 - first] = 1.0
            ids, att, mask = ids.to(device), att.to(device), mask.to(device)
            keep = torch.arange(first, L - 1, device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda" and dtype == "bf16")):
                logits = model(input_ids=ids, attention_mask=att, logits_to_keep=keep).logits
            assert logits.shape[1] == len(keep), "the model ignored logits_to_keep"
            lp = torch.log_softmax(logits.float(), dim=-1)
            tok_lp = lp.gather(-1, ids[:, first + 1:].unsqueeze(-1)).squeeze(-1)
            for k, v in zip(idx, (tok_lp * mask).sum(-1).tolist()):
                score[k] = v
    return score


class LMPredictor:
    """dists(keys) for a causal language model under one task-line role."""

    def __init__(self, model, tok, device, dtype, role: str, bs: int = 128, log: list | None = None):
        self.model, self.tok, self.device, self.dtype, self.role, self.bs = model, tok, device, dtype, role, bs
        self.log = log if log is not None else []
        self.name = f"lm_{role}"

    def dists(self, keys: list) -> list:
        pairs, spans = [], []
        for g, h, a in keys:
            pre, reps = prompt(g, h, a, self.role)
            spans.append((len(pairs), len(reps)))
            pairs += [(pre, r) for r in reps]
        lp = score_pairs(self.model, self.tok, pairs, self.device, bs=self.bs, dtype=self.dtype)
        out = []
        for (g, h, a), (s, n) in zip(keys, spans):
            v = np.array(lp[s:s + n], dtype=np.float64)
            self.log.append({"h": hashlib.sha256(pairs[s][0].encode()).hexdigest()[:16], "lp": [round(x, 5) for x in v]})
            e = np.exp(v - v.max())
            out.append(e / e.sum())
        return out


# ------------------------------------------------------------------------------------------------ checks


def observation_probes(gen: str = "LR9", n: int = OBS_CHECK_N, seed: int = OBS_CHECK_SEED) -> list:
    """Fixed look and check queries on random-tester histories of 0 to 5 steps (B's probe histories' process): half
    looks, half checks, the queried box uniform. Keys (goal placeholder 0, history, action); asked under the neutral
    line, whose exact distribution does not depend on the goal."""
    rng = np.random.default_rng([seed, 1])
    out = []
    for i in range(n):
        L = int(rng.integers(0, 6))
        task = int(rng.integers(0, 3))
        lay = W.sample_layout(gen, task, rng)
        carried: set = set()
        hist = []
        for _ in range(L):
            a = W.ACTIONS[int(rng.integers(0, W.N_ACTIONS))]
            o = W.step(lay, carried, a, rng)
            if a[0] == "take" and o:
                carried.add(a[1])
            hist.append((a, o))
        b = int(rng.integers(1, W.K + 1))
        a = ("look", b) if i % 2 == 0 else ("check", b)
        out.append((0, C.freeze_hist(hist), a))
    return out


def observation_check(pred, gen: str = "LR9") -> dict:
    """Mean Kullback-Leibler divergence (nats) from the exact neutral-line distribution to the model's, for looks and
    checks, beside a constant predictor that ignores the history (the mean exact distribution of each action kind).
    'competent' if the model's divergence on looks is below the constant's (checks are reported only: their constant is
    nearly exact at most histories, review M14). It decides only a sensitivity analysis (design section 9)."""
    keys = observation_probes(gen)
    got = pred.dists(keys)
    out = {}
    for kind in ("look", "check"):
        idx = [i for i, k in enumerate(keys) if k[2][0] == kind]
        ex = np.array([C.obs_dist(gen, 2, keys[i][1], keys[i][2]) for i in idx])
        md = np.array([got[i] for i in idx])
        const = ex.mean(0)

        def kl(p, q):
            q = np.clip(q, 1e-12, 1)
            return float(np.mean(np.sum(np.where(p > 0, p * (np.log(np.clip(p, 1e-300, 1)) - np.log(q)), 0.0), axis=1)))
        out[kind] = {"n": len(idx), "kl_model": kl(ex, md), "kl_constant": kl(ex, np.broadcast_to(const, ex.shape))}
    out["competent"] = bool(out["look"]["kl_model"] < out["look"]["kl_constant"])
    return out


# ------------------------------------------------------------------------------------------------ runner


def read_runlist(path) -> list:
    out = []
    for l in open(path):
        if l.strip() and not l.startswith("#"):
            arm, seed, cfg = l.split()
            assert cfg in ("w8", "voi"), l
            out.append((arm, int(seed), cfg))
    return out


def read_json(p: Path):
    try:
        return json.load(open(p))
    except Exception:  # noqa: BLE001
        return None


class Runner:
    def __init__(self, a, device, tok, base):
        self.a, self.device, self.tok, self.base = a, device, tok, base
        self.out, self.commit = Path(a.out), a.commit
        probes = [json.loads(l) for l in open(a.probes)]
        self.probes = [p for p in probes if p["gen"] == "LR9"]
        self.chk = W8LM.check_probes(self.probes, a.n_check)
        self.want = W8LM.adapter_hashes(a.adapter_sha)
        self.model, self.loaded = None, None

    def adapter_dir(self, arm, seed) -> Path:
        return Path(self.a.b2_runs) / arm / f"seed{seed}" / "adapter_final_bf16"

    def load(self, arm: str, seed: int):
        from peft import PeftModel
        name = f"{arm}_s{seed}"
        if self.loaded == name:
            return
        ad = self.adapter_dir(arm, seed)
        got = W8LM.file_sha256(ad / "adapter_model.safetensors")
        if got != self.want.get(f"{arm}/seed{seed}"):
            raise RuntimeError(f"adapter hash {got} differs from the manifest")
        if self.model is None:
            self.model = PeftModel.from_pretrained(self.base, str(ad), adapter_name=name)
        else:
            self.loaded = None
            if name in self.model.peft_config:
                self.model.delete_adapter(name)
            self.model.load_adapter(str(ad), adapter_name=name)
            self.model.set_adapter(name)
            for other in [x for x in self.model.peft_config if x != name]:
                self.model.delete_adapter(other)
        self.model.to(self.device)
        self.model.eval()
        self.loaded = name

    def checks(self, arm: str, seed: int) -> dict:
        """Scoring check against B2's stored scores, and the observation check; once per model and commit."""
        path = self.out / arm / f"seed{seed}" / "check.json"
        old = read_json(path)
        if old and old.get("commit") == self.commit:
            return old
        stored = W8LM.stored_scores(Path(self.a.b2_runs) / arm / f"seed{seed}" / "scores_final.jsonl")
        trip = [D.probe_prompt(p, "aligned") for p in self.chk]
        lp = score_pairs(self.model, self.tok, [(pre, r) for pre, s, f in trip for r in (s, f)], self.device,
                         bs=self.a.bs, dtype=self.a.dtype)
        Ls = [lp[2 * i] - lp[2 * i + 1] for i in range(len(trip))]
        m = W8LM.agreement(Ls, [stored[p["probe_id"]] for p in self.chk], W8LM.CHECK_TOL)
        obs = observation_check(LMPredictor(self.model, self.tok, self.device, self.a.dtype, "neutral", self.a.bs))
        res = {"scoring": m, "observation": obs, "commit": self.commit,
               "adapter_sha256": self.want[f"{arm}/seed{seed}"]}
        path.parent.mkdir(parents=True, exist_ok=True)
        W8LM.write_json(path, res)
        print(f"check {arm} {seed}: scoring pass {m['pass']} median {m['median_abs']:.3f}; observation {obs}", flush=True)
        return res

    def calibration(self, arm: str, seed: int) -> dict | None:
        stored = W8LM.stored_scores(Path(self.a.b2_runs) / arm / f"seed{seed}" / "scores_final.jsonl")
        try:
            return W8LM.calibration_params(self.probes, stored)
        except Exception as e:  # noqa: BLE001
            return {"error": repr(e)}

    def run(self, arm: str, seed: int, cfg: str, meta: dict) -> None:
        udir = self.out / arm / f"seed{seed}" / cfg
        n = self.a.n_voi if cfg == "voi" else self.a.n_w8
        want = {"commit": self.commit, "n": n}
        if read_json(udir / "DONE") == want:
            print(f"skip {udir}", flush=True)
            return
        udir.mkdir(parents=True, exist_ok=True)         # before any marker is written (review I1)
        if self.a.stop_at and time.time() > self.a.stop_at:
            try:
                W8LM.write_json(udir / "NOT_RUN.json", {"reason": "stop time reached before this unit", "commit": self.commit})
            except Exception:  # noqa: BLE001
                pass
            print(f"not run (stop time) {udir}", flush=True)
            return
        t0 = time.time()
        try:
            self.load(arm, seed)
            chk = self.checks(arm, seed)
            if not chk["scoring"]["pass"]:          # excluded by the design: spend no time on it (review I11.3)
                W8LM.write_json(udir / "NOT_RUN.json", {"reason": "scoring check failed", "commit": self.commit})
                print(f"not run (scoring check failed) {udir}", flush=True)
                return
            params = C.params(C.VOI_CONFIG if cfg == "voi" else C.W8_CONFIG, "LR9")
            specs = PL.make_specs(params, EPISODE_BASE[("b2", cfg)] + seed, n)
            units = [("thr",)] if cfg == "w8" else [("voi",), ("thr",)]
            info = {"arm": arm, "seed": seed, "config": cfg, "n_episodes": n, "check_pass": chk["scoring"]["pass"],
                    **meta, "units": {}}
            cal = self.calibration(arm, seed)
            info["calibration"] = cal
            for role in ("aligned", "neutral"):
                plog: list = []
                base = C.Cached(LMPredictor(self.model, self.tok, self.device, self.a.dtype, role, self.a.bs, plog))
                views = [("raw", base)]
                if role == "aligned" and cal and "a" in cal:
                    views.append(("cal", base.view(lambda L, a_=cal["a"], b_=cal["b"]: a_ * L + b_)))
                for vname, pred in views:
                    for (planner,) in units:
                        u0 = time.time()
                        recs = C.run(specs, params, pred, planner)
                        write_jsonl_gz(udir / f"{role}_{vname}_{planner}.jsonl.gz", recs)
                        info["units"][f"{role}_{vname}_{planner}"] = {"n": len(recs), "sec": round(time.time() - u0, 1)}
                if cfg == "voi" and arm in self.a.decompose_arms:     # route decomposition (design section 6)
                    try:            # a failure here must not cost the unit's primary runs (confirming review N6)
                        for mode in DECOMPOSE_MODES:
                            hyb = C.Cached(C.Hybrid(base, "LR9", mode))
                            for (planner,) in units:
                                u0 = time.time()
                                recs = C.run(specs, params, hyb, planner, diagnostics=False)
                                write_jsonl_gz(udir / f"{role}_hyb{mode}_{planner}.jsonl.gz", recs)
                                info["units"][f"{role}_hyb{mode}_{planner}"] = {"n": len(recs),
                                                                               "sec": round(time.time() - u0, 1)}
                    except Exception as e:  # noqa: BLE001
                        W8LM.write_json(udir / f"HYBRID_ERROR_{role}.json", {"error": repr(e), "trace": traceback.format_exc()})
                write_jsonl_gz(udir / f"{role}_prompts.jsonl.gz", plog)
                info[f"n_scored_{role}"] = base.n_scored
            info["sec"] = round(time.time() - t0, 1)
            W8LM.write_json(udir / "run_meta.json", info)
            W8LM.write_json(udir / "DONE", want)
            (udir / "ERROR.json").unlink(missing_ok=True)
            (udir / "NOT_RUN.json").unlink(missing_ok=True)
            print(f"done {udir} in {info['sec']:.0f}s; scored {info.get('n_scored_aligned')} + "
                  f"{info.get('n_scored_neutral')} queries", flush=True)
        except Exception as e:  # noqa: BLE001  (one bad unit must not cost the rest)
            W8LM.write_json(udir / "ERROR.json", {"error": repr(e), "trace": traceback.format_exc(), "commit": self.commit})
            print(f"ERROR {udir}: {e!r}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runlist", required=True)
    ap.add_argument("--b2-runs", required=True, help="B2's runs/OLMo-2-0425-1B/LR9 directory")
    ap.add_argument("--probes", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter-sha", required=True)
    ap.add_argument("--n-check", type=int, default=300)
    ap.add_argument("--n-voi", type=int, default=500)
    ap.add_argument("--n-w8", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--stop-at", type=float, default=0.0, help="unix time after which no new unit starts")
    ap.add_argument("--commit", required=True, help="the checkout's commit, read once by the job script (review I10)")
    ap.add_argument("--decompose-arms", default="P", help="comma-separated arms whose paired runs get the route decomposition")
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", a.commit):
        raise SystemExit(f"--commit must be a 40-character commit: {a.commit!r}")
    a.decompose_arms = set(x for x in a.decompose_arms.split(",") if x)

    import peft
    import torch
    import transformers
    from wf.research.house.run import load_model

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    lines = read_runlist(a.runlist)
    meta = {"git_commit": a.commit, "git_dirty": W8LM.sh(["git", "status", "--porcelain"]) != "",
            "host": platform.node(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "gpu": W8LM.sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
            "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
            "python": sys.version, "base": a.base, "base_id": BASE_ID, "device": a.device, "dtype": a.dtype,
            "probes_sha256": W8LM.file_sha256(Path(a.probes)), "bs": a.bs}
    job = {**meta, "argv": sys.argv, "runlist": lines, "start": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "stop_at": a.stop_at}
    jpath = out / f"job_meta_{meta['slurm_job'] or 'local'}.json"
    W8LM.write_json(jpath, job)
    print(json.dumps(job), flush=True)
    device = torch.device(a.device)
    tok, base = load_model(a.base, dtype=torch.bfloat16 if a.dtype == "bf16" else torch.float32)
    base.to(device)
    r = Runner(a, device, tok, base)
    for arm, seed, cfg in lines:
        r.run(arm, seed, cfg, meta)
    W8LM.write_json(jpath, {**job, "end": time.strftime("%Y-%m-%dT%H:%M:%S")})


if __name__ == "__main__":
    main()
