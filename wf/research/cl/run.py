"""CL scoring (notes/research/CL_design.md, sections 4 and 9).

    python -m wf.research.cl.run --model TAG --partition smoke|gate|eval --root DIR [--plan minimal|expanded]
                                 [--limit-s SECONDS] [--mock]

Partitions (episode sets with disjoint seeds, config.py):
  smoke      N_SMOKE episodes, goal-neutral role only: tokenization gate, agreement of the batched path with
             one-at-a-time scoring, and timing. Contrast-blind: no goal-conditioned prompt is scored.
  gate       N_GATE episodes, goal-neutral role only: the competence gate's data.
  gate_goal  the gate-fit episodes (first half of the gate episodes), goal role only, for the role-specific
             calibration maps (secondary); refused unless the gate says evaluate.
  eval       the plan's evaluation episodes, both roles; refused unless gates/<model>.json says evaluate (same code).
Every partition runs the agreement check (batched path against one-at-a-time scoring, 48 prompts from several
episodes and every role of the partition) and, for the cached path, refuses a block in which more than 1% of the
prompts missed the shared prefix (review finding 2). The shared prefix is computed from the same sample in every
partition: prompts of four episodes in both roles (the goal-role prompts of the sample are tokenized, never scored), so
it ends at "History:\nTask: " for every model. The evaluation also measures the numerical noise between two batch
compositions (numerical_noise.json; review finding 13).

Output DIR/<partition>/<model>/: run_meta.json (commit, model, revision, environment, GPU; a resumed run refuses any
change), tokenization.json, agreement.json, scores.jsonl (one record per episode: its spec hash and, per role, the 102
yes/no log-odds L and answer masses, appended as each block of episodes finishes), timing.jsonl, and DONE.json, written
atomically (temporary file, then rename) only when every requested episode is saved. A rerun resumes. --limit-s stops
cleanly before the job's time limit (exit 3, partial). --mock scores with a deterministic synthetic world model (exact
probabilities plus a planted line shift and noise) and is refused outside a directory whose path contains "mock" or a
pytest temporary directory; the analysis refuses mock scores in a real root.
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

from wf.research.cl import config as K
from wf.research.cl import core as C
from wf.research.cl import prompts as PR

BLOCK = 8          # episodes per scoring call


def write_atomic(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def append_jsonl(path: Path, rec: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: Path) -> list[dict]:
    """Records; a torn last line (a job killed while writing) is dropped and cut from the file."""
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        cut = data.rfind(b"\n") + 1
        with path.open("r+b") as f:
            f.truncate(cut)
        data = data[:cut]
    return [json.loads(x) for x in data.decode().splitlines() if x.strip()]


def git_state() -> dict:
    def run(*a):
        try:
            return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""
    return {"commit": run("rev-parse", "HEAD"), "tag": run("describe", "--tags", "--exact-match", "HEAD"),
            "clean": run("status", "--porcelain", "--untracked-files=normal", "--", "wf", "pace", "scripts") == ""}


def code_hash() -> str:
    """SHA-256 over this package's source files (identifies the code when git is not available, e.g. an exec dir)."""
    h = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        h.update(p.name.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def partition_episodes(partition: str, plan: str | None) -> tuple[list, list]:
    """(specs, roles) of a partition."""
    if partition == "smoke":
        return C.make_specs(K.ENV, K.SMOKE_SEED, K.N_SMOKE), ["neutral"]
    if partition == "gate":
        return C.make_specs(K.ENV, K.GATE_SEED, K.N_GATE), ["neutral"]
    if partition == "gate_goal":
        return C.make_specs(K.ENV, K.GATE_SEED, K.N_GATE // 2), ["goal"]
    if partition == "eval":
        return C.make_specs(K.ENV, K.EVAL_SEED, K.N_PLANS[plan]), ["goal", "neutral"]
    raise ValueError(partition)


def episode_prompts(spec, role: str) -> list[list[dict]]:
    h = C.WC.freeze_hist(spec.prefix)
    return [PR.messages(spec.task, role, hh, q, K.ENV.gen) for hh, q in C.layout_queries(spec.task, h)]


def prefix_sample() -> list[list[dict]]:
    """The prompts the shared prefix is computed from, the same in every partition: 9 prompts from each of the first
    four smoke episodes in both roles. Their longest common token prefix ends inside the task line."""
    out = []
    for s in C.make_specs(K.ENV, K.SMOKE_SEED, 4):
        for r in PR.ROLES:
            out += episode_prompts(s, r)[::12]
    return out


def agreement_sample(specs: list, roles: list) -> list[list[dict]]:
    """48 prompts spread over up to six episodes and every role of the partition."""
    out = []
    eps = specs[:6]
    per = max(1, 48 // (len(eps) * len(roles)))
    for s in eps:
        for r in roles:
            out += episode_prompts(s, r)[::max(1, C.N_QUERIES // per)][:per]
    return out[:48]


# ------------------------------------------------------------------------------------------------ mock world model


class MockScorer:
    """Deterministic synthetic world model for tests and dry runs: L = logit of the exact probability (clipped to
    [0.02, 0.98]) plus 0.6 nats on goal takes when the task line names the goal, plus N(0, 0.5^2) noise fixed by the
    prompt's text. Reads the prompt back through prompts' rendering, so it exercises the real prompt path."""

    mode = "mock"

    def __init__(self, shift: float = 0.6):
        self.shift = shift
        self.cands = (1, 2)
        self.stats = {"prompts": 0, "uncached": 0, "sec": 0.0, "tokens": 0}
        self._index: dict = {}
        self.spec = None
        self.load_report = {"mock": True}

    def register(self, spec, role: str) -> None:
        h = C.WC.freeze_hist(spec.prefix)
        for (hh, q), m in zip(C.layout_queries(spec.task, h), episode_prompts(spec, role)):
            self._index[m[1]["content"]] = (spec.task, role, hh, q)

    def tokenization_gate(self, sample):
        return {"ok": True, "mock": True, "n_prompts": len(sample), "fast_path_mismatches": 0}

    def set_prefix(self, sample):
        return {"mode": "mock"}

    def _one(self, m):
        goal, role, hh, q = self._index[m[1]["content"]]
        p = C._exact(K.ENV.gen, goal, hh, q)
        p = 0.5 if p is None else p
        x = math.log(min(max(p, 0.02), 0.98)) - math.log1p(-min(max(p, 0.02), 0.98))
        if role == "goal" and q[0] == "take":
            x += self.shift
        z = int.from_bytes(hashlib.sha256(m[1]["content"].encode()).digest()[:8], "little")
        x += 0.5 * np.random.default_rng(z).standard_normal()
        return (x, 0.9)

    def score(self, msgs_list):
        self.stats["prompts"] += len(msgs_list)
        return [self._one(m) for m in msgs_list]

    def reference(self, msgs_list):
        return self.score(msgs_list)


# ------------------------------------------------------------------------------------------------ the loop


def run(model: str, partition: str, root: Path, plan: str | None = None, limit_s: float | None = None,
        mock: bool = False, scorer=None) -> int:
    t_start = time.time()
    if mock and not ("mock" in str(root) or "pytest" in str(root)):
        raise SystemExit("--mock is refused outside a mock or pytest directory")
    out = root / partition / model
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE.json").exists():
        print(f"{out}: already done", flush=True)
        return 0
    specs, roles = partition_episodes(partition, plan)
    gs = git_state()
    if partition in ("eval", "gate_goal"):
        g = root / "gates" / f"{model}.json"
        if not g.exists():
            raise SystemExit(f"no gate file {g}: evaluation refused")
        gate = json.loads(g.read_text())
        if not gate.get("evaluate"):
            raise SystemExit(f"{model} did not pass the competence gate: evaluation refused")
        if gate.get("code_hash") != code_hash():
            raise SystemExit("the gate was written by different code: evaluation refused")
    meta = {"model": model, "partition": partition, "plan": plan, "n_episodes": len(specs), "roles": roles,
            "env": K.ENV.__dict__, "prompt_sha": PR.prompt_sha(K.ENV.gen), "code_hash": code_hash(),
            "commit": gs["commit"], "tag": gs["tag"], "exec_tag": os.environ.get("CL_TAG", ""), "mock": bool(mock),
            "spec_hashes_sha": hashlib.sha256("".join(C.spec_hash(s, K.ENV) for s in specs).encode()).hexdigest()}
    mp = out / "run_meta.json"
    if mp.exists():
        old = json.loads(mp.read_text())
        for k in ("model", "partition", "plan", "n_episodes", "roles", "prompt_sha", "code_hash", "spec_hashes_sha",
                  "mock"):
            if old.get(k) != meta[k]:
                raise SystemExit(f"resume refused: {k} differs ({old.get(k)} vs {meta[k]})")
    if scorer is None:
        if mock:
            scorer = MockScorer()
        else:
            from wf.research.cl.lm import Scorer
            from wf.research.cl.models import ROSTER
            scorer = Scorer(model, bs=32 if ROSTER[model].model_class == "causal" else 8)
    if isinstance(scorer, MockScorer):
        for s in specs:
            for r in roles:
                scorer.register(s, r)
    t_load = time.time() - t_start
    sample = [m for r in roles for m in episode_prompts(specs[0], r)[:24] + episode_prompts(specs[0], r)[-12:]]
    tg = scorer.tokenization_gate(sample)
    write_atomic(out / "tokenization.json", tg)
    if not tg["ok"]:
        raise SystemExit(f"{model}: tokenization gate failed: {tg.get('problems', [])[:3]}")
    pf = scorer.set_prefix(prefix_sample())
    meta.update({"load_report": scorer.load_report, "prefix": pf, "python": platform.python_version(),
                 "host": platform.node(), "gpu": _gpu_name()})
    write_atomic(mp, meta)
    if not (out / "agreement.json").exists():
        ag_msgs = agreement_sample(specs, roles)
        from wf.research.cl.lm import agreement
        write_atomic(out / "agreement.json", agreement(scorer.score(ag_msgs), scorer.reference(ag_msgs)))
    sp = out / "scores.jsonl"
    done = {r["eid"]: r["spec"] for r in read_jsonl(sp)}
    todo = []
    for s in specs:
        h = C.spec_hash(s, K.ENV)
        if s.eid in done:
            if done[s.eid] != h:
                raise SystemExit(f"episode {s.eid}: saved scores were made for a different episode")
            continue
        todo.append(s)
    longest = 0.0
    for i in range(0, len(todo), BLOCK):
        if limit_s is not None and time.time() - t_start + 1.5 * longest > limit_s:
            write_atomic(out / "PARTIAL.json", {"saved": len(read_jsonl(sp)), "of": len(specs), "at": time.time()})
            print(f"{model} {partition}: stopping before the time limit, {len(read_jsonl(sp))}/{len(specs)} saved")
            return 3
        t0 = time.time()
        blk = todo[i:i + BLOCK]
        msgs = [m for s in blk for r in roles for m in episode_prompts(s, r)]
        before = scorer.stats["uncached"]
        res = scorer.score(msgs)
        if not all(math.isfinite(x[0]) and math.isfinite(x[1]) for x in res):
            raise SystemExit("non-finite readout")
        if scorer.stats["uncached"] - before > 0.01 * len(msgs):
            raise SystemExit(f"{scorer.stats['uncached'] - before} of {len(msgs)} prompts missed the shared prefix")
        k = 0
        for s in blk:
            rec = {"eid": s.eid, "spec": C.spec_hash(s, K.ENV), "task": s.task, "roles": {}}
            for r in roles:
                part = res[k:k + C.N_QUERIES]
                k += C.N_QUERIES
                rec["roles"][r] = {"L": [round(x[0], 6) for x in part], "mass": [round(x[1], 6) for x in part]}
            append_jsonl(sp, rec)
        longest = max(longest, time.time() - t0)
        append_jsonl(out / "timing.jsonl", {"episodes": len(blk), "prompts": len(msgs), "sec": time.time() - t0,
                                            "load_sec": t_load})
        print(f"{model} {partition}: {i + len(blk)}/{len(todo)} new episodes, {time.time() - t_start:.0f}s", flush=True)
    recs = read_jsonl(sp)
    want = {s.eid: C.spec_hash(s, K.ENV) for s in specs}
    got = {r["eid"]: r["spec"] for r in recs}
    if got != want:
        raise SystemExit(f"{out}: saved episodes do not match the partition; DONE not written")
    if partition == "eval" and not (out / "numerical_noise.json").exists():
        write_atomic(out / "numerical_noise.json", numerical_noise(scorer, specs, recs))
    st = scorer.stats
    write_atomic(out / "DONE.json", {"n_episodes": len(specs), "prompts_this_invocation": st["prompts"],
                                     "sec_scoring_this_invocation": st["sec"],
                                     "sec_per_prompt": st["sec"] / st["prompts"] if st["prompts"] else None,
                                     "scores_sha256": hashlib.sha256(sp.read_bytes()).hexdigest()})
    (out / "PARTIAL.json").unlink(missing_ok=True)
    print(f"{model} {partition}: DONE ({time.time() - t_start:.0f}s)", flush=True)
    return 0


def numerical_noise(scorer, specs: list, recs: list) -> dict:
    """Rescore the goal-neutral prompts of two evaluation episodes in a different batch composition (mixed with the
    goal-role prompts of a third) and compare with the saved scores: the role-independent numerical noise of the
    scoring path, reported beside the line's distortion."""
    saved = {r["eid"]: r for r in recs}
    a, b, c = specs[0], specs[1], specs[2]
    msgs = episode_prompts(c, "goal")[::2] + episode_prompts(a, "neutral") + episode_prompts(b, "neutral")
    res = scorer.score(msgs)
    k = len(episode_prompts(c, "goal")[::2])
    new = np.array([x[0] for x in res[k:]])
    old = np.array(saved[a.eid]["roles"]["neutral"]["L"] + saved[b.eid]["roles"]["neutral"]["L"])
    d = np.abs(new - old)
    return {"n": int(len(d)), "median_abs": float(np.median(d)), "p90_abs": float(np.quantile(d, 0.9)),
            "max_abs": float(d.max())}


def _gpu_name() -> str:
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        return "none"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.cl.run")
    ap.add_argument("--model", required=True)
    ap.add_argument("--partition", required=True, choices=("smoke", "gate", "gate_goal", "eval"))
    ap.add_argument("--root", required=True)
    ap.add_argument("--plan", choices=tuple(K.N_PLANS))
    ap.add_argument("--limit-s", type=float)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args(argv)
    if a.partition == "eval" and not a.plan:
        ap.error("--plan is required for eval")
    return run(a.model, a.partition, Path(a.root), a.plan, a.limit_s, a.mock)


if __name__ == "__main__":
    sys.exit(main())
