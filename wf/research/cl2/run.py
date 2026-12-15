"""CL2 scoring (notes/research/CL2_design.md, sections 5, 7 and 9).

    python -m wf.research.cl2.run --model TAG --partition smoke|gate|gate_goal|eval --root DIR
                                  [--tier minimal|preferred] [--limit-s SECONDS] [--mock]

  smoke      12 handover states (their own seed), neutral first line only: tokenization, answer mass, the repeat check,
             the second numerical path, the fp32-against-bf16 comparison, seconds per prompt, memory. No goal or
             swapped prompt is ever scored, so no contrast exists.
  gate       240 states, neutral first line only, plus the repeat check and the second path on 20 judge states.
  gate_goal  the 120 map-fitting states with the goal's first line (secondary role-specific maps); needs a passed gate.
  eval       the tier's episodes: each language-model arm's closed loop, every score cached and saved, plus the 18
             handover questions under the swapped first line; needs a passed gate made by the same code.

Files in DIR/<partition>/<model>/: run_meta.json (a resumed run refuses any change), tokenization.json, repeat.json,
paths.json (both members of every pair), scores.jsonl (one record per state or episode, fsynced), timing.jsonl, DONE.json
(written last, atomically). A rerun resumes; --limit-s stops cleanly (exit 3). Mock scores are refused outside a mock or
pytest directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

from wf.research.cl import core as C
from wf.research.cl.run import append_jsonl, git_state, read_jsonl, write_atomic
from wf.research.cl2 import arms as A
from wf.research.cl2 import config as K
from wf.research.cl2 import loop as LP
from wf.research.cl2 import prompts as PR
from wf.research.cl2 import world as WO

SCORING_FILES = ("arms.py", "config.py", "gate.py", "lm.py", "loop.py", "planner.py", "prompts.py", "run.py", "world.py")
PARTITIONS = ("smoke", "gate", "gate_goal", "eval")


def code_hash() -> str:
    """SHA-256 over every source that decides what is asked, scored, gated or done in the loop (CL2's own and the CL,
    house and W8 files they import). The readout, the simulation and the analysis are not in it: they read saved scores."""
    here = Path(__file__).resolve().parent
    h = hashlib.sha256()
    files = [here / f for f in SCORING_FILES]
    files += [here.parent / "cl" / f for f in ("core.py", "encode.py", "models.py", "prompts.py", "run.py", "weights.py")]
    files += sorted((here.parent / "house").glob("*.py"))
    files += [here.parent / "w8" / "planner.py", here.parent / "w8c" / "core.py"]
    for p in files:
        h.update(f"{p.parent.name}/{p.name}".encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def specs_of(partition: str, tier: str | None) -> list:
    if partition == "smoke":
        return WO.make_specs(K.env(), K.SMOKE_SEED, K.N_SMOKE)
    if partition in ("gate", "gate_goal"):
        sp = [C.make_spec(K.env(K.L0 + i % K.H), K.GATE_SEED, i) for i in range(K.N_GATE)]
        return sp if partition == "gate" else [s for s in sp if is_fit(s.eid)]
    return WO.make_specs(K.env(), K.EVAL_SEED, K.TIERS[tier]["n"])


def is_fit(i: int) -> bool:
    """Fitting and judging states alternate in blocks of 6, so both halves hold every history length."""
    return (i // K.H) % 2 == 0


def gate_state(specs: list) -> WO.State:
    """The gate's states as the planner would meet them: i % 6 extra steps of history leave 6 - i % 6 steps."""
    st = WO.start(specs, K.H, K.KT)
    st.t = np.array([K.H - s.eid % K.H for s in specs])
    return st


def spec_sha(s) -> str:
    h = C.WC.freeze_hist(s.prefix)
    raw = json.dumps([s.eid, s.task, [int(s.layout[0]), int(s.layout[1]), [int(x) for x in s.layout[2]]], LP.hist_key(h)])
    return hashlib.sha256(raw.encode() + np.asarray(s.look_u).tobytes()).hexdigest()[:16]


def prompts_of(spec, variant: str) -> list:
    h = C.WC.freeze_hist(spec.prefix)
    return [PR.messages(spec.task, variant, h, q, K.GEN) for q in WO.questions(spec.task)]


# ------------------------------------------------------------------------------------------------ mock


class MockScorer:
    """Deterministic synthetic world model: exact log-odds (clipped) / 0.5, + `shift` nats on goal takes under the goal
    line and `settled` nats more on settled ones, + noise fixed by the prompt text. Reads the prompt back from its text."""

    precision, load_report, device = "mock", {"mock": True}, "cpu"

    def __init__(self, shift: float = 0.6, settled: float = 0.0, noise: float = 0.5):
        self.shift, self.settled, self.noise = shift, settled, noise
        self.stats = {"prompts": 0, "sec": 0.0, "tokens": 0}

    def tokenization_gate(self, sample):
        return {"ok": True, "mock": True, "n_prompts": len(sample)}

    def _one(self, m):
        from wf.research.house import world as W
        u = m[1]["content"]
        body, rest = u.split("\n\nAction: ")
        lines = body.split("\n")[1:]
        task = next(i for i in range(3) if lines[0] == f"Task: {W.task_text(i)}.")
        acts = {W.action_text(a): a for a in W.ACTIONS}
        hist = []
        for x, y in zip(lines[1::2], lines[2::2]):
            a = acts[x.lstrip("> ").strip()]
            outs = C.LOOK_OUTCOMES if a[0] == "look" else (True, False)
            hist.append((a, next(o for o in outs if W.obs_text(a, o) == y)))
        a = acts[rest.split("\n")[0]]
        q = a if a[0] == "take" else ("lock", a[1]) if a[0] == "check" else ("see", int("report a coin" in rest), a[1])
        goal = q[1] if q[0] != "lock" else 0
        p = C._exact(K.GEN, goal, tuple(hist), q)
        x = float(A.logit(np.clip(p, A.FLOOR, 1 - A.FLOOR))) / 0.5
        if task == goal and q[0] == "take":
            x += self.shift + (self.settled if p <= 1e-12 else 0.0)
        z = int.from_bytes(hashlib.sha256(u.encode()).digest()[:8], "little")
        return round(x + self.noise * float(np.random.default_rng(z).standard_normal()), 6), 0.9

    def score(self, ms):
        self.stats["prompts"] += len(ms)
        return [self._one(m) for m in ms]

    second_path = score

    def own_logits_difference(self, ms):
        return 0.0

    def peak_gb(self):
        return 0.0

    def to_bf16(self):
        pass


# ------------------------------------------------------------------------------------------------ measurement checks


def repeat_check(scorer, msgs: list) -> dict:
    """The same prompts twice, the second time in reverse order: a deterministic path gives identical scores."""
    a = scorer.score(msgs)
    b = scorer.score(msgs[::-1])[::-1]
    d = [abs(x[0] - y[0]) for x, y in zip(a, b)]
    return {"n": len(d), "max_abs": max(d), "n_different": sum(x > 0 for x in d), "limit": K.REPEAT_MAX_ABS,
            "ok": max(d) <= K.REPEAT_MAX_ABS, "head_check_max_abs": scorer.own_logits_difference(msgs[:8])}


def pair_summary(a, b) -> dict:
    d = np.abs(np.asarray(a) - np.asarray(b))
    return {"n": int(d.size), "median_abs": float(np.median(d)), "p90_abs": float(np.quantile(d, .9)),
            "max_abs": float(d.max()), "rms": float(np.sqrt((d ** 2).mean()))}


# ------------------------------------------------------------------------------------------------ the run


def run(model: str, partition: str, root: Path, tier: str | None = None, limit_s: float | None = None,
        mock: bool = False, scorer=None) -> int:
    t0 = time.time()
    if mock and not ("mock" in str(root) or "pytest" in str(root)):
        raise SystemExit("--mock is refused outside a mock or pytest directory")
    out = root / partition / model
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE.json").exists():
        print(f"{out}: already done", flush=True)
        return 0
    gate = None
    if partition in ("gate_goal", "eval"):
        gp = root / "gates" / f"{model}.json"
        if not gp.exists():
            raise SystemExit(f"no gate file {gp}: refused")
        gate = json.loads(gp.read_text())
        if not gate.get("evaluate"):
            raise SystemExit(f"{model} did not pass the gate: refused")
        if gate.get("code_hash") != code_hash():
            raise SystemExit("the gate was written by different code: refused")
    specs, gs = specs_of(partition, tier), git_state()
    arms = list(K.TIERS[tier]["arms"]) if partition == "eval" else []
    meta = {"model": model, "partition": partition, "tier": tier, "n": len(specs), "arms": arms, "code_hash": code_hash(),
            "prompt_sha": PR.prompt_sha(K.GEN), "precision": K.PRECISION[model], "mock": bool(mock),
            "specs_sha": hashlib.sha256("".join(map(spec_sha, specs)).encode()).hexdigest(),
            "commit": gs["commit"], "exec_tag": os.environ.get("CL2_TAG", "")}
    mp = out / "run_meta.json"
    if mp.exists():
        old = json.loads(mp.read_text())
        bad = [k for k in meta if k not in ("commit", "exec_tag") and old.get(k) != meta[k]]
        if bad:
            raise SystemExit(f"resume refused: {bad} differ")
    if scorer is None:
        if mock:
            scorer = MockScorer()
        else:
            from wf.research.cl2.lm import Scorer
            scorer = Scorer(model, K.PRECISION[model])
    variant = "goal" if partition == "gate_goal" else "neutral"
    tk = scorer.tokenization_gate(prompts_of(specs[0], variant) + prompts_of(specs[1], variant))
    write_atomic(out / "tokenization.json", tk)
    if not tk["ok"]:
        raise SystemExit(f"{model}: tokenization gate failed: {tk.get('problems', [])[:3]}")
    write_atomic(mp, {**meta, "load_report": scorer.load_report, "python": platform.python_version(),
                      "host": platform.node(), "gpu": _gpu()})
    load_s = time.time() - t0
    if not (out / "repeat.json").exists():                     # neutral prompts, except in gate_goal
        sample = [m for s in specs[:6] for m in prompts_of(s, variant)[::2]][:48]
        write_atomic(out / "repeat.json", repeat_check(scorer, sample))
    if not json.loads((out / "repeat.json").read_text())["ok"]:
        raise SystemExit(f"{model}: the same prompts did not give the same scores; not assessable")
    sp = out / "scores.jsonl"
    done = {r["eid"]: r["spec"] for r in read_jsonl(sp)}
    for s in specs:
        if s.eid in done and done[s.eid] != spec_sha(s):
            raise SystemExit(f"{out}: unit {s.eid} was saved for another episode")
    todo = [s for s in specs if s.eid not in done]
    longest = 0.0
    for i, s in enumerate(todo):
        if limit_s is not None and time.time() - t0 + 2 * longest > limit_s:
            write_atomic(out / "PARTIAL.json", {"saved": len(read_jsonl(sp)), "of": len(specs)})
            print(f"{model} {partition}: stopped before the limit, {len(read_jsonl(sp))}/{len(specs)} saved", flush=True)
            return 3
        t1, n0 = time.time(), scorer.stats["prompts"]
        cache = LP.Cache(scorer, K.GEN)
        hist, every = C.WC.freeze_hist(s.prefix), np.ones(WO.NQ, bool)
        rec = {"eid": s.eid, "spec": spec_sha(s), "goal": s.task}
        if partition == "eval":
            rec["arms"] = {a: LP.run_arm(s, LP.lm_predict(A.ARMS[a], cache, gate["maps"], s.task, K.GEN)) for a in arms}
            cache.get(s.task, "swapped", hist, every)
        else:
            cache.get(s.task, variant, hist, every)
        rec["scores"] = cache.scores
        append_jsonl(sp, rec)
        dt = time.time() - t1
        longest = max(longest, dt)
        append_jsonl(out / "timing.jsonl", {"eid": s.eid, "prompts": scorer.stats["prompts"] - n0, "sec": dt,
                                            "load_sec": load_s})
        if i % 25 == 24:
            print(f"{model} {partition}: {i + 1}/{len(todo)} new units, {time.time() - t0:.0f}s", flush=True)
    recs = {r["eid"]: r for r in read_jsonl(sp)}
    if {e: r["spec"] for e, r in recs.items()} != {s.eid: spec_sha(s) for s in specs}:
        raise SystemExit(f"{out}: saved units do not match the partition; DONE not written")
    if partition in ("smoke", "gate") and not (out / "paths.json").exists():
        measure_paths(scorer, partition, specs, recs, out)
    write_atomic(out / "DONE.json", {"n": len(specs), "peak_gb": scorer.peak_gb(),
                                     "scores_sha256": hashlib.sha256(sp.read_bytes()).hexdigest()})
    (out / "PARTIAL.json").unlink(missing_ok=True)
    print(f"{model} {partition}: DONE ({time.time() - t0:.0f}s)", flush=True)
    return 0


def measure_paths(scorer, partition: str, specs: list, recs: dict, out: Path) -> None:
    """Numerical noise on neutral prompts: the single-sequence score against a right-padded pair; in the smoke also
    against the model cast to bf16 (single sequence and padded pair). Every pair is saved."""
    sel = specs if partition == "smoke" else [s for s in specs if not is_fit(s.eid)][:K.PATH_STATES]
    msgs = [m for s in sel for m in prompts_of(s, "neutral")]
    base = [x for s in sel for x in recs[s.eid]["scores"]["neutral"][LP.hist_key(C.WC.freeze_hist(s.prefix))][0]]
    res = {"eids": [s.eid for s in sel], "single": base, "padded_pair": [x[0] for x in scorer.second_path(msgs)]}
    res["summary"] = {"padded_pair_vs_single": pair_summary(res["padded_pair"], base)}
    if partition == "smoke" and scorer.precision != "bf16":
        scorer.to_bf16()
        t = time.time()
        res["bf16_single"] = [x[0] for x in scorer.score(msgs)]
        res["bf16_sec_per_prompt"] = (time.time() - t) / len(msgs)
        res["bf16_padded_pair"] = [x[0] for x in scorer.second_path(msgs)]
        res["summary"]["bf16_single_vs_single"] = pair_summary(res["bf16_single"], base)
        res["summary"]["bf16_padded_pair_vs_bf16_single"] = pair_summary(res["bf16_padded_pair"], res["bf16_single"])
    write_atomic(out / "paths.json", res)


def _gpu() -> str:
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        return "none"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.cl2.run")
    ap.add_argument("--model", required=True, choices=tuple(K.PRECISION))
    ap.add_argument("--partition", required=True, choices=PARTITIONS)
    ap.add_argument("--root", required=True)
    ap.add_argument("--tier", choices=tuple(K.TIERS))
    ap.add_argument("--limit-s", type=float)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args(argv)
    if a.partition == "eval" and not a.tier:
        ap.error("--tier is required for eval")
    return run(a.model, a.partition, Path(a.root), a.tier, a.limit_s, a.mock)


if __name__ == "__main__":
    sys.exit(main())
