"""DR3p GPU runner: DR3's Qwen3-1.7B-Base adapters as world models for W8c's two planners on stratified episode sets
(notes/research/DR3p_design.md, sections 4 to 9).

    python -m wf.research.dr3p.lm run --out DIR --runlist FILE --dr3-runs DR3/runs/D --probes DR3/probes/probes.jsonl \
        --episodes REFS --dr3-metrics DR3_metrics.json --base SNAP --adapter-sha DR3/runs/ADAPTERS.sha256 --commit C \
        [--stop-at UNIX]
    python -m wf.research.dr3p.lm timing --out DIR --dr3-runs ... --probes ... --timing-set FILE --base SNAP \
        --adapter-sha ... --commit C --arms r0 --seeds 1400 1401 1402 1403 1404 1405

RUNLIST lines: ARM SEED, seed by seed, r0 first within each seed (if r0 fails its scoring check, the seed's other arms are
not run: every primary test needs r0). One base model is loaded once; each adapter is swapped in (W8c's load_adapter /
set_adapter / delete_adapter pattern) after its SHA-256 is checked against DR3's manifest. The run mode scores with
W8c's scorer only (wf.research.w8c.lm.score_pairs through LMPredictor; design section 9): the packed and gather scorers
exist for the timing mode's agreement record and are never used in a run.

Before any model: gate part A (wf.research.dr3p.gate). Per model, before its unit:
  * scoring check: 300 of DR3's own probes for the arm's world (stratified as W8's check), rescored with W8c's scorer
    and compared with DR3's stored aligned-line scores (W8's tolerance); a model that fails is not run;
  * observation check (W8c's: looks and checks on fixed histories, neutral line; not a gate).
The unit: for each role (aligned, neutral), every query of every episode's whole lookahead tree (unpruned, so it
contains every history any policy of either planner can reach) is scored in one bulk call, then the value-of-
information planner and the threshold planner run on that cache (W8c's core.run, unchanged) without calling the model
again (a test proves it). Records carry the episode's stratum. The cache is saved, so the analysis computes exact
policy values and hybrids on CPU without any further scoring. After the first model: gate part B. A seed is begun only
if all its models fit before the stop time at the longest unit so far.

The timing mode scores the neutral line only, runs no planner, and writes only timings and agreement statistics: it
computes no planner outcome and no goal effect.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from wf.research.dr3p import config as K
from wf.research.dr3p import episodes as E
from wf.research.dr3p import pack as PK
from wf.research.house import data as D
from wf.research.w8 import lm_loop as W8LM
from wf.research.w8 import planner as PL
from wf.research.w8c import core as C
from wf.research.w8c import lm as W8CLM
from wf.research.w8c.sym import write_jsonl_gz


# ------------------------------------------------------------------------------------------------ keys on disk


def key_to_json(k) -> list:
    g, h, a = k
    return [g, [[list(x), sorted(o) if isinstance(o, frozenset) else bool(o)] for x, o in h], list(a)]


def key_from_json(j) -> tuple:
    g, h, a = j
    return (int(g), tuple((tuple(x), frozenset(o) if x[0] == "look" else bool(o)) for x, o in h), tuple(a))


def write_cache(path: Path, cache: dict) -> None:
    write_jsonl_gz(path, [{"k": key_to_json(k), "d": [float(x) for x in v]} for k, v in cache.items()])


def read_cache(path: Path) -> dict:
    with gzip.open(path, "rt") as f:
        return {key_from_json(r["k"]): np.array(r["d"], dtype=float) for r in map(json.loads, f)}


# ------------------------------------------------------------------------------------------------ checks


def check_probes(probes: list, gen: str, n: int = K.CHECK_N, seed: int = K.CHECK_SEED) -> list:
    """W8's stratified check subset (wf.research.w8.lm_loop.check_probes) for the arm's world."""
    rng = np.random.default_rng(seed)
    out = []
    for stratum in ("settled", "low", "mid", "high"):
        pool = sorted([p for p in probes if p["set"] == "int" and p["gen"] == gen and p.get("stratum") == stratum],
                      key=lambda p: p["probe_id"])
        idx = rng.choice(len(pool), size=min(n // 4, len(pool)), replace=False)
        out.extend(pool[i] for i in sorted(idx))
    return out


def stored_scores(path: Path, role: str) -> dict:
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r["role"] == role and r["tag_mode"] == "none":
            out[r["probe_id"]] = r["L_full"]
    return out


def tree_keys(specs: list, params) -> list:
    """Every query of every episode's paired-configuration lookahead tree at the first planner decision, in a fixed
    order (the root's 18 actions, then each child's goal takes), without pruning: a superset of what expand() asks."""
    out = []
    for s in specs:
        st = PL.EpisodeState.start(s, params)
        g, h = st.goal, C.freeze_hist(st.hist)
        root = C.node_queries(g, h, st.steps_left, st.takes_left)
        out += root
        for key in root:
            a = key[2]
            if a[0] == "take":
                continue
            for o in C.outcomes(a):
                out += C.node_queries(g, h + ((a, o),), st.steps_left - 1, st.takes_left)
    return list(dict.fromkeys(out))


# ------------------------------------------------------------------------------------------------ runner


def score_and_plan(make_predictor, specs: list, strata: list, params, udir: Path, info: dict, sync=lambda: None) -> None:
    """The unit's work for one model (design sections 9 and 10): per role, score the whole unpruned lookahead tree in one
    bulk call, run both planners on that cache (W8c's core.run, unchanged), write records (with strata), the cache and
    the prompt log, and record the scoring rate. make_predictor(role, log) returns a batch predictor."""
    for role in K.ROLES:
        plog: list = []
        pred = C.Cached(make_predictor(role, plog))
        sync()
        u0 = time.time()
        pred.prefetch(tree_keys(specs, params))      # the whole tree, unpruned: every history any policy reaches
        sync()
        score_sec = time.time() - u0
        n_seq = int(sum(len(C.outcomes(k[2])) for k in pred.cache))
        for planner in ("voi", "thr"):
            p0 = time.time()
            recs = C.run(specs, params, pred, planner)
            for r, st in zip(recs, strata):
                r["stratum"] = st
            write_jsonl_gz(udir / f"{role}_{planner}.jsonl.gz", recs)
            info["units"][f"{role}_{planner}"] = {"n": len(recs), "sec": round(time.time() - p0, 1)}
        write_cache(udir / f"{role}_cache.jsonl.gz", pred.cache)
        write_jsonl_gz(udir / f"{role}_prompts.jsonl.gz", plog)
        info[f"score_sec_{role}"] = round(score_sec, 1)
        info[f"n_scored_{role}"] = pred.n_scored
        info[f"rate_{role}"] = {"sequences": n_seq, "seq_per_sec": round(n_seq / max(score_sec, 1e-9), 1)}


class Runner:
    def __init__(self, a, device, tok, base):
        self.a, self.device, self.tok, self.base = a, device, tok, base
        self.out, self.commit = Path(a.out), a.commit
        self.probes = [json.loads(l) for l in open(a.probes)]
        self.want = W8LM.adapter_hashes(a.adapter_sha)       # "./D/<arm>/seed<k>/adapter_final_bf16/adapter_model.safetensors"
        self.model, self.loaded = None, None
        self.swap_sec: list = []
        self.unit_sec: list = []
        self.last_info: dict | None = None

    def adapter_dir(self, arm, seed) -> Path:
        return Path(self.a.dr3_runs) / arm / f"seed{seed}" / "adapter_final_bf16"

    def manifest_key(self, arm, seed) -> str:
        return f"./D/{arm}/seed{seed}/adapter_final_bf16/adapter_model.safetensors"

    def load(self, arm: str, seed: int) -> float:
        """W8c's swap pattern (wf.research.w8c.lm.Runner.load) with DR3's manifest; returns the swap seconds."""
        import torch
        from peft import PeftModel
        name = f"{arm}_s{seed}"
        if self.loaded == name:
            return 0.0
        ad = self.adapter_dir(arm, seed)
        got = W8LM.file_sha256(ad / "adapter_model.safetensors")
        if got != self.want.get(self.manifest_key(arm, seed)):
            raise RuntimeError(f"adapter hash {got} differs from DR3's manifest")
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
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
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        self.swap_sec.append(dt)
        self.loaded = name
        return dt

    def scoring_check(self, arm: str, seed: int, role: str) -> dict:
        gen = K.GEN_OF_ARM[arm]
        chk = check_probes(self.probes, gen)
        stored = stored_scores(Path(self.a.dr3_runs) / arm / f"seed{seed}" / "scores_final.jsonl", role)
        trip = [D.probe_prompt(p, role) for p in chk]
        t0 = time.time()
        lp = W8CLM.score_pairs(self.model, self.tok, [(pre, r) for pre, s, f in trip for r in (s, f)], self.device,
                               bs=self.a.bs, dtype=self.a.dtype)
        Ls = [lp[2 * i] - lp[2 * i + 1] for i in range(len(trip))]
        m = W8LM.agreement(Ls, [stored[p["probe_id"]] for p in chk], W8LM.CHECK_TOL)
        m.update({"role": role, "sec": round(time.time() - t0, 2), "n_probes": len(chk)})
        return m

    def pack_check(self, keys: list, role: str = "neutral") -> dict:
        import torch
        t0 = time.time()
        a = PK.PackedPredictor(self.model, self.tok, self.device, self.a.dtype, role, self.a.tok_budget, self.a.bs)
        x = a.logprobs(keys)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.time()
        y = PK.plain_logprobs(self.model, self.tok, keys, role, self.device, self.a.dtype, self.a.bs)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.time()
        m = PK.agreement(x, y, K.PACK_TOL)
        m.update({"n_keys": len(keys), "packed_sec": round(t1 - t0, 3), "plain_sec": round(t2 - t1, 3),
                  "fallback_keys": a.stats.get("fallback_keys", 0)})
        return m

    def run(self, arm: str, seed: int, meta: dict) -> None:
        udir = self.out / arm / f"seed{seed}"
        want = {"commit": self.commit}
        if W8LM.read_json(udir / "DONE") == want:
            print(f"skip {udir}", flush=True)
            return
        udir.mkdir(parents=True, exist_ok=True)
        if self.a.stop_at and time.time() > self.a.stop_at:
            try:
                W8LM.write_json(udir / "NOT_RUN.json", {"reason": "stop time reached before this unit", "commit": self.commit})
            except Exception:  # noqa: BLE001
                pass
            print(f"not run (stop time) {udir}", flush=True)
            return
        t0 = time.time()
        try:
            import torch
            gen = K.GEN_OF_ARM[arm]
            set_rec = E.read(Path(self.a.episodes) / "episodes" / gen / f"seed{seed}.json")
            pairs = E.specs_of(set_rec)
            specs, strata = [s for _, s in pairs], [st for st, _ in pairs]
            params = E.params(gen)
            swap = self.load(arm, seed)
            info = {"arm": arm, "seed": seed, "gen": gen, "n_episodes": len(specs), "episode_set": E.set_hash(set_rec),
                    "swap_sec": round(swap, 3), **meta, "units": {}}
            info["scoring_check"] = self.scoring_check(arm, seed, "aligned")
            if not info["scoring_check"]["pass"]:
                W8LM.write_json(udir / "NOT_RUN.json", {"reason": "scoring check failed", "commit": self.commit,
                                                        "check": info["scoring_check"]})
                print(f"not run (scoring check failed) {udir}", flush=True)
                return
            info["scorer"] = "W8c score_pairs (unpacked, bfloat16 head)"      # locked (design section 9)
            info["observation_check"] = W8CLM.observation_check(
                W8CLM.LMPredictor(self.model, self.tok, self.device, self.a.dtype, "neutral", self.a.bs), gen)
            sync = (lambda: torch.cuda.synchronize()) if self.device.type == "cuda" else (lambda: None)
            score_and_plan(lambda role, log: W8CLM.LMPredictor(self.model, self.tok, self.device, self.a.dtype, role,
                                                               self.a.bs, log),
                           specs, strata, params, udir, info, sync)
            info["sec"] = round(time.time() - t0, 1)
            W8LM.write_json(udir / "run_meta.json", info)
            W8LM.write_json(udir / "DONE", want)
            (udir / "ERROR.json").unlink(missing_ok=True)
            (udir / "NOT_RUN.json").unlink(missing_ok=True)
            self.unit_sec.append(info["sec"])
            self.last_info = info
            print(f"done {udir} in {info['sec']:.0f}s; scored "
                  f"{info.get('n_scored_aligned')} + {info.get('n_scored_neutral')} queries in "
                  f"{info.get('score_sec_aligned')} + {info.get('score_sec_neutral')} s", flush=True)
        except Exception as e:  # noqa: BLE001
            W8LM.write_json(udir / "ERROR.json", {"error": repr(e), "trace": traceback.format_exc(), "commit": self.commit})
            print(f"ERROR {udir}: {e!r}", flush=True)


def gather_logprobs(model, tok, keys: list, role: str, device, dtype="bf16", bs: int = 384,
                    phases: dict | None = None) -> list:
    """Per key, reply log-probabilities by score_pairs_gather (unpacked; logits only where needed)."""
    pairs, spans = [], []
    for g, h, a in keys:
        pre, reps = W8CLM.prompt(g, h, a, role)
        spans.append((len(pairs), len(reps)))
        pairs += [(pre, r) for r in reps]
    lp = PK.score_pairs_gather(model, tok, pairs, device, bs=bs, dtype=dtype, phases=phases)
    return [np.array(lp[s:s + n], dtype=np.float64) for s, n in spans]


def timing(r: Runner, arms: list, seeds: list, set_path: Path, n_plain: int) -> dict:
    """Contrast-blind timing: neutral line only, no planner. Per adapter: swap seconds, the scoring check on the neutral
    role, and the packed scorer on every tree query of the timing set (with a phase breakdown). On the first two
    adapters also the unpacked gather scorer on every tree query, and on the first adapter W8c's unpacked scorer on the
    first n_plain episodes' queries and the three-way agreement on 400 queries; on the last adapter the packed scorer
    again with twice the token budget."""
    import torch
    rec = E.read(set_path)
    pairs = E.specs_of(rec)
    specs = [s for _, s in pairs]
    params = E.params(rec["gen"])
    keys = tree_keys(specs, params)
    keys_plain = tree_keys(specs[:n_plain], params)
    sync = (lambda: torch.cuda.synchronize()) if r.device.type == "cuda" else (lambda: None)
    out = {"n_episodes": len(specs), "n_keys": len(keys), "n_seqs": int(sum(len(C.outcomes(k[2])) for k in keys)),
           "models": []}
    todo = [(a, s) for a in arms for s in seeds]
    for idx, (arm, seed) in enumerate(todo):
        m = {"arm": arm, "seed": seed}
        m["swap_sec"] = round(r.load(arm, seed), 3)
        m["scoring_check"] = r.scoring_check(arm, seed, "neutral")
        stats, ph = {}, {}
        p = PK.PackedPredictor(r.model, r.tok, r.device, r.a.dtype, "neutral", r.a.tok_budget, r.a.bs, None, stats, ph)
        sync(); t0 = time.time()
        p.logprobs(keys)
        sync()
        m["packed_sec"] = round(time.time() - t0, 2)
        m["packed_stats"], m["packed_phases"] = stats, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in ph.items()}
        if idx < 2:
            ph = {}
            sync(); t0 = time.time()
            gather_logprobs(r.model, r.tok, keys, "neutral", r.device, r.a.dtype, r.a.bs, ph)
            sync()
            m["gather_sec"] = round(time.time() - t0, 2)
            m["gather_phases"] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in ph.items()}
        if idx == 0:
            sync(); t0 = time.time()
            PK.plain_logprobs(r.model, r.tok, keys_plain, "neutral", r.device, r.a.dtype, r.a.bs)
            sync()
            m["plain_sec"] = round(time.time() - t0, 2)
            m["plain_n_keys"] = len(keys_plain)
            m["plain_n_seqs"] = int(sum(len(C.outcomes(k[2])) for k in keys_plain))
            ck = keys_plain[:K.PACK_CHECK_N]
            x = PK.PackedPredictor(r.model, r.tok, r.device, r.a.dtype, "neutral", r.a.tok_budget, r.a.bs).logprobs(ck)
            y = PK.plain_logprobs(r.model, r.tok, ck, "neutral", r.device, r.a.dtype, r.a.bs)
            z = gather_logprobs(r.model, r.tok, ck, "neutral", r.device, r.a.dtype, r.a.bs)
            m["agree_packed_plain"] = PK.agreement(x, y, K.PACK_TOL)
            m["agree_gather_plain"] = PK.agreement(z, y, K.PACK_TOL)
            m["agree_packed_gather"] = PK.agreement(x, z, K.PACK_TOL)
            sync(); t0 = time.time()                    # the same packed pass again, after the other scorers ran
            PK.PackedPredictor(r.model, r.tok, r.device, r.a.dtype, "neutral", r.a.tok_budget, r.a.bs).logprobs(keys)
            sync()
            m["packed_repeat_sec"] = round(time.time() - t0, 2)
        if idx == len(todo) - 1:
            ph = {}
            p2 = PK.PackedPredictor(r.model, r.tok, r.device, r.a.dtype, "neutral", 2 * r.a.tok_budget, r.a.bs,
                                    None, {}, ph)
            sync(); t0 = time.time()
            p2.logprobs(keys)
            sync()
            m["packed_2x_budget_sec"] = round(time.time() - t0, 2)
            m["packed_2x_budget_phases"] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in ph.items()}
        out["models"].append(m)
        print(json.dumps(m), flush=True)
    sw = [m["swap_sec"] for m in out["models"][1:]]
    out["swap_sec_after_first"] = {"n": len(sw), "mean": float(np.mean(sw)) if sw else None,
                                   "max": float(np.max(sw)) if sw else None}
    ps = [m["packed_sec"] for m in out["models"]]
    out["packed_sec_per_model_mean"] = float(np.mean(ps))
    out["packed_seq_per_sec"] = out["n_seqs"] / float(np.mean(ps))
    gs = [m["gather_sec"] for m in out["models"] if "gather_sec" in m]
    out["gather_seq_per_sec"] = out["n_seqs"] / float(np.mean(gs)) if gs else None
    first = out["models"][0]
    out["plain_seq_per_sec"] = first["plain_n_seqs"] / first["plain_sec"]
    return out


def read_runlist(path) -> list:
    """[(seed, [arms])] in file order; every line is 'ARM SEED'; a seed's arms stay together."""
    out: list = []
    for line in open(path):
        if line.strip() and not line.startswith("#"):
            arm, seed = line.split()
            if out and out[-1][0] == int(seed):
                out[-1][1].append(arm)
            else:
                out.append((int(seed), [arm]))
    return out


def r0_failed(r, seed: int) -> bool:
    """True if this seed's r0 unit was not run because its scoring check failed (the runlist puts r0 first)."""
    j = W8LM.read_json(r.out / "r0" / f"seed{seed}" / "NOT_RUN.json")
    return bool(j and j.get("reason") == "scoring check failed")


def run_all(r: Runner, a, meta: dict) -> None:
    """The run (design section 10). Gate part A before any model (wf.research.dr3p.gate.gate_a), then seeds in the
    runlist's order; a seed is begun only if all its models fit before the stop time at the longest unit measured so
    far (the per-unit guard: the stop rule, not the estimate, protects the deadline). After the first model, gate part
    B (its scoring check passed, the policy-value replay agrees with the run's first actions) and the rate record. A
    failed gate writes gate.json with pass false and the job does no further work."""
    from wf.research.dr3p import gate as G
    out = Path(a.out)
    ga = G.gate_a(a, r.want)
    G.write(out, {"part_a": ga, "pass": ga["pass"]})
    if not ga["pass"]:
        print(f"gate A failed: {ga}", flush=True)
        return
    plan = read_runlist(a.runlist)
    est = a.est_unit_sec
    first = True
    for seed, arms in plan:
        left = (a.stop_at or float("inf")) - time.time()
        need = len(arms) * (max(r.unit_sec) if r.unit_sec else est) * 1.15 + 30     # longest measured unit x 1.15
        if left < need:
            for arm in arms:
                d = r.out / arm / f"seed{seed}"
                d.mkdir(parents=True, exist_ok=True)
                if W8LM.read_json(d / "DONE") != {"commit": r.commit}:
                    W8LM.write_json(d / "NOT_RUN.json", {"reason": f"time guard: {left:.0f}s left, seed needs {need:.0f}s",
                                                         "commit": r.commit})
            print(f"seed {seed} not begun: {left:.0f}s left, needs {need:.0f}s", flush=True)
            continue
        for arm in arms:
            r.run(arm, seed, meta)
            if first:
                first = False
                try:
                    gb = G.gate_b(r, arm, seed, a)
                except Exception as e:  # noqa: BLE001  (a crash in the gate is a failed gate; review I5)
                    gb = {"pass": False, "error": repr(e), "trace": traceback.format_exc()}
                G.write(out, {"part_a": ga, "part_b": gb, "pass": gb["pass"]})
                if not gb["pass"]:
                    print(f"gate B failed: {gb}", flush=True)
                    return
            if arm == "r0" and r0_failed(r, seed):
                rest = arms[arms.index(arm) + 1:]
                for other in rest:
                    d = r.out / other / f"seed{seed}"
                    d.mkdir(parents=True, exist_ok=True)
                    W8LM.write_json(d / "NOT_RUN.json", {"reason": "this seed's r0 failed its scoring check; every "
                                                         "primary test needs r0", "commit": r.commit})
                print(f"seed {seed}: r0 failed its scoring check; its other arms are not run", flush=True)
                break


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "timing"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--runlist")
    ap.add_argument("--dr3-runs", required=True, help="DR3's runs/D directory")
    ap.add_argument("--probes", required=True, help="DR3's main probe file")
    ap.add_argument("--episodes", help="the prepare job's root (version.json, prep_ok.json, episodes/, refs/)")
    ap.add_argument("--dr3-metrics", help="DR3's DR3_metrics.json (gate: SHA-256 and competence)")
    ap.add_argument("--timing-set", help="timing: one stratified episode set")
    ap.add_argument("--arms", nargs="*", default=["r0"])
    ap.add_argument("--seeds", type=int, nargs="*", default=[1400, 1401, 1402, 1403, 1404, 1405])
    ap.add_argument("--n-plain", type=int, default=10)
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter-sha", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--bs", type=int, default=384)
    ap.add_argument("--tok-budget", type=int, default=65536)
    ap.add_argument("--est-unit-sec", type=float, default=K.EST_UNIT_SEC,
                    help="initial per-model estimate for the seed-wise time guard; replaced by the longest measured unit")
    ap.add_argument("--stop-at", type=float, default=0.0)
    ap.add_argument("--commit", required=True)
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", a.commit):
        raise SystemExit(f"--commit must be a 40-character commit: {a.commit!r}")

    import peft
    import torch
    import transformers
    from wf.research.house.run import load_model

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    meta = {"git_commit": a.commit, "host": platform.node(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "gpu": W8LM.sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
            "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
            "python": sys.version, "base": a.base, "base_id": K.BASE_ID, "device": a.device, "dtype": a.dtype,
            "probes_sha256": W8LM.file_sha256(Path(a.probes)), "bs": a.bs, "tok_budget": a.tok_budget,
            "scorer": "W8c score_pairs" if a.mode == "run" else "timing: packed, gather and W8c score_pairs"}
    job = {**meta, "argv": sys.argv, "mode": a.mode, "start": time.strftime("%Y-%m-%dT%H:%M:%S"), "stop_at": a.stop_at}
    jpath = out / f"job_meta_{meta['slurm_job'] or 'local'}.json"
    W8LM.write_json(jpath, job)
    print(json.dumps(job), flush=True)
    device = torch.device(a.device)
    t0 = time.time()
    tok, base = load_model(a.base, dtype=torch.bfloat16 if a.dtype == "bf16" else torch.float32)
    base.to(device)
    job["base_load_sec"] = round(time.time() - t0, 1)
    r = Runner(a, device, tok, base)
    if a.mode == "timing":
        res = {**meta, "base_load_sec": job["base_load_sec"], **timing(r, a.arms, a.seeds, Path(a.timing_set), a.n_plain)}
        W8LM.write_json(out / "timing.json", res)
    else:
        run_all(r, a, meta)
    W8LM.write_json(jpath, {**job, "end": time.strftime("%Y-%m-%dT%H:%M:%S"),
                            "swap_sec": [round(x, 3) for x in r.swap_sec]})


if __name__ == "__main__":
    main()
