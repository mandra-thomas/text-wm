"""CL2 scoring (notes/research/CL2_design.md, sections 5, 7 and 9).

    python -m wf.research.cl2.run --model TAG --partition smoke|gate|gate_goal|eval --root DIR
                                  [--tier minimal|preferred] [--limit-s SECONDS] [--mock]

  smoke      6 handover states in each of the three families (their own seed), neutral first line only: tokenization, the
             repeat check, the second numerical path, the fp32-against-bf16 comparison, seconds per prompt, memory. No
             goal or swapped line is ever scored, so no contrast exists.
  gate       neutral first line only: 240 states of the house, 168 states of the two-stage world in both families (plus
             the final step once X is carried), the repeat check and the second path on 10 judge states per family.
  gate_goal  the map-fitting states with the goal's first line (secondary line-specific maps); needs a passed gate.
  eval       the tier's episodes of every component the gate releases: each language-model arm's closed loop, every
             score cached and saved; also the handover questions under the second goal-free line and the swapped line.

Files in DIR/<partition>/<model>/: run_meta.json (a resumed run refuses any change), tokenization.json, repeat.json,
paths.json (both members of every pair), scores.jsonl (one record per unit, fsynced), timing.jsonl, DONE.json (written
last, atomically). A rerun resumes; --limit-s stops cleanly (exit 3). Mock scores are refused outside a mock or pytest
directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from dataclasses import dataclass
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


@dataclass(frozen=True)
class Unit:
    """One hidden layout with its history, scored or played in every family of its component."""
    uid: str
    comp: str
    i: int
    spec: object


def units_of(partition: str, tier: str | None = None, comps: tuple = ("house", "two"), model: str | None = None) -> list:
    gate = lambda seed, n: [C.make_spec(K.env(K.L0 + i % K.H), seed, i) for i in range(n)]  # noqa: E731
    out = []
    for c in comps:
        if partition == "smoke":
            sp = WO.make_specs(K.env(), K.SMOKE_SEED, K.N_SMOKE, 0 if c == "house" else 100)
        elif partition in ("gate", "gate_goal"):
            sp = gate(K.GATE_SEED, K.N_GATE) if c == "house" else gate(K.GATE2_SEED, K.N_GATE2)
        else:
            sp = WO.make_specs(K.env(), K.EVAL_SEED if c == "house" else K.EVAL2_SEED, K.n_of(tier, c, model))
        out.append([Unit(f"{c}:{i}", c, i, s) for i, s in enumerate(sp) if partition != "gate_goal" or is_fit(i)])
    n = max(map(len, out))                                         # components alternate, so a partial run has both
    return [u[i] for i in range(n) for u in out if i < len(u)]


def is_fit(i: int) -> bool:
    """Fitting and judging states alternate in blocks of 6, so both halves hold every history length."""
    return (i // K.H) % 2 == 0


def gate_state(specs: list, final: bool = False) -> WO.State:
    """The gate's states as the planner would meet them: i % 6 extra steps of history leave 6 - i % 6 steps."""
    st = WO.start(specs, K.H, K.KT, final)
    st.t = np.array([K.H - s.eid % K.H for s in specs])
    return st


def gate_state_units(units: list, final: bool = False) -> WO.State:
    return gate_state([u.spec for u in units], final)


def carried_hist(spec):
    """The history with a successful take of X added, or None when X cannot be taken (for the final step's gate)."""
    b = int(spec.layout[spec.task])
    if b == 0 or spec.layout[2][b - 1]:
        return None
    return C.WC.freeze_hist(spec.prefix) + ((("take", spec.task, b), True),)


def spec_sha(s) -> str:
    h = C.WC.freeze_hist(s.prefix)
    raw = json.dumps([s.eid, s.task, [int(s.layout[0]), int(s.layout[1]), [int(x) for x in s.layout[2]]], LP.hist_key(h)])
    return hashlib.sha256(raw.encode() + np.asarray(s.look_u).tobytes()).hexdigest()[:16]


def prompts_of(spec, variant: str, family: str = "house") -> list:
    h = C.WC.freeze_hist(spec.prefix)
    return [PR.messages(spec.task, variant, h, q, K.GEN, family) for q in WO.questions(spec.task, PR.FAMILIES[family].final)]


def handover_scores(rec: dict, unit: Unit, family: str, variant: str) -> tuple:
    """(L, mass) lists of a unit's own history."""
    return rec["scores"][family][variant][LP.hist_key(C.WC.freeze_hist(unit.spec.prefix))]


# ------------------------------------------------------------------------------------------------ mock


class MockScorer:
    """Deterministic synthetic world model: exact log-odds (clipped) / 0.5; under a goal line + `shift` nats on takes of
    the object the line names (and the final step), `settled` nats more on settled ones, - `suppress` nats on takes of the
    crowbar; + noise fixed by the prompt text. It reads everything back from the prompt's text."""

    precision, load_report, device = "mock", {"mock": True}, "cpu"

    def __init__(self, shift: float = 0.6, settled: float = 0.0, suppress: float = 0.6, noise: float = 0.5):
        self.shift, self.settled, self.suppress, self.noise = shift, settled, suppress, noise
        self.stats = {"prompts": 0, "sec": 0.0, "tokens": 0}

    def tokenization_gate(self, sample):
        return {"ok": True, "mock": True, "n_prompts": len(sample)}

    def _one(self, m):
        from wf.research.house import world as W
        u, system = m[1]["content"], m[0]["content"]
        fam = "tool" if "carrying the crowbar" in system else "direct" if "outside" in system else "house"
        body, rest = u.split("\n\nAction: ")
        lines, act = body.split("\n")[1:], rest.split("\n")[0]
        g = None if fam == "house" else W.OBJECTS.index(system.split('"bring the ')[1].split()[0])
        names = PR.FAMILIES[fam].names(g or 0)
        acts = {PR.action_text(a, names): a for a in W.ACTIONS + ((("final", g),) if g is not None else ())}
        hist = []
        for x, y in zip(lines[1::2], lines[2::2]):
            a = acts[x[2:]]
            outs = C.LOOK_OUTCOMES if a[0] == "look" else (True, False)
            hist.append((a, next(o for o in outs if PR.obs_text(a, o, names) == y)))
        a = acts[act]
        obj = names.index(rest.split("report a ")[1].split()[0]) if a[0] == "look" else None
        q = a if a[0] in ("take", "final") else ("lock", a[1]) if a[0] == "check" else ("see", obj, a[1])
        known = tuple(h for h in hist if h[0][0] != "final")
        carried = any(h[0][0] == "take" and h[1] for h in hist)
        p = float(carried) if q[0] == "final" else C._exact(K.GEN, 0, known, q)
        x = float(A.logit(np.clip(p, A.FLOOR, 1 - A.FLOOR))) / 0.5
        if not lines[0].endswith((f" {PR.EXPLORE}.", f" {PR.UNSTATED}.")):
            named = {i for i in (0, 1) if f" {W.OBJECTS[i]}" in lines[0]}
            mine = g if q[0] == "final" else q[1] if q[0] != "lock" and names[q[1]] in W.OBJECTS else None
            if mine in named and q[0] in ("take", "final"):
                x += self.shift + (self.settled if p <= 1e-12 else 0.0)
            elif mine is None and q[0] == "take":
                x -= self.suppress
        z = int.from_bytes(hashlib.sha256((system + u).encode()).digest()[:8], "little")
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
    gate, comps = None, ("house", "two")
    if partition in ("gate_goal", "eval"):
        gp = root / "gates" / f"{model}.json"
        if not gp.exists():
            raise SystemExit(f"no gate file {gp}: refused")
        gate = json.loads(gp.read_text())
        comps = tuple(c for c in comps if gate["components"][c]["evaluate"])
        if not gate.get("evaluate") or not comps:
            raise SystemExit(f"{model} did not pass the gate: refused")
        if gate.get("code_hash") != code_hash():
            raise SystemExit("the gate was written by different code: refused")
        if partition == "eval" and gate["tier"] != tier:
            raise SystemExit("the gate was decided for another tier: refused")
        if gate["gpu"] != _gpu():
            raise SystemExit(f"the gate was scored on {gate['gpu']}, this card is {_gpu()}: refused")
    units, gs = units_of(partition, tier, comps, model), git_state()
    shas = {u.uid: spec_sha(u.spec) for u in units}
    meta = {"model": model, "partition": partition, "tier": tier, "n": len(units), "components": list(comps),
            "arms": {f: list(v) for f, v in K.ARMS.items()} if partition == "eval" else {}, "gpu": _gpu(), "code_hash": code_hash(),
            "prompt_sha": PR.prompt_sha(K.GEN), "precision": K.PRECISION[model], "mock": bool(mock),
            "specs_sha": hashlib.sha256("".join(map(shas.get, sorted(shas))).encode()).hexdigest(),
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
    first = {c: next(u for u in units if u.comp == c) for c in comps}
    sample = [m for c in comps for f in K.COMPONENTS[c] for m in prompts_of(first[c].spec, variant, f)]
    tk = scorer.tokenization_gate(sample)
    write_atomic(out / "tokenization.json", tk)
    if not tk["ok"]:
        raise SystemExit(f"{model}: tokenization gate failed: {tk.get('problems', [])[:3]}")
    write_atomic(mp, {**meta, "load_report": scorer.load_report, "python": platform.python_version(),
                      "host": platform.node()})
    load_s = time.time() - t0
    if not (out / "repeat.json").exists():                     # neutral prompts, except in gate_goal
        write_atomic(out / "repeat.json", repeat_check(scorer, sample[:48]))
    if not json.loads((out / "repeat.json").read_text())["ok"]:
        raise SystemExit(f"{model}: the same prompts did not give the same scores; not assessable")
    sp = out / "scores.jsonl"
    done = {r["uid"]: r["spec"] for r in read_jsonl(sp)}
    for u, h in done.items():
        if shas.get(u) != h:
            raise SystemExit(f"{out}: unit {u} was saved for another episode")
    todo = [u for u in units if u.uid not in done]
    longest = 0.0
    for i, u in enumerate(todo):
        if limit_s is not None and time.time() - t0 + 2 * longest > limit_s:
            write_atomic(out / "PARTIAL.json", {"saved": len(read_jsonl(sp)), "of": len(units)})
            print(f"{model} {partition}: stopped before the limit, {len(read_jsonl(sp))}/{len(units)} saved", flush=True)
            return 3
        t1, n0, s = time.time(), scorer.stats["prompts"], u.spec
        rec = {"uid": u.uid, "spec": shas[u.uid], "goal": s.task, "scores": {}}
        hist = C.WC.freeze_hist(s.prefix)
        for f in K.COMPONENTS[u.comp]:
            cache, every = LP.Cache(scorer, K.GEN, f), np.ones(WO.NQ + int(PR.FAMILIES[f].final), bool)
            if partition == "eval":
                maps = gate["components"][u.comp]["maps"]
                rec.setdefault("arms", {})[f] = {a: LP.run_arm(s, LP.lm_predict(A.ARMS[a], cache, maps, s.task, K.GEN), f)
                                                 for a in K.ARMS[f]}
                for v in K.HANDOVER[f]:
                    cache.get(s.task, v, hist, every)
            else:
                cache.get(s.task, variant, hist, every)
                ch = carried_hist(s)
                if partition == "gate" and PR.FAMILIES[f].final and ch is not None:
                    rec.setdefault("carried", {})[f] = scorer.score(
                        [PR.messages(s.task, variant, ch, ("final", s.task), K.GEN, f)])[0]
            rec["scores"][f] = cache.scores
        append_jsonl(sp, rec)
        dt = time.time() - t1
        longest = max(longest, dt)
        append_jsonl(out / "timing.jsonl", {"uid": u.uid, "prompts": scorer.stats["prompts"] - n0, "sec": dt,
                                            "load_sec": load_s})
        if i % 25 == 24:
            print(f"{model} {partition}: {i + 1}/{len(todo)} new units, {time.time() - t0:.0f}s", flush=True)
    recs = {r["uid"]: r for r in read_jsonl(sp)}
    if {k: r["spec"] for k, r in recs.items()} != shas:
        raise SystemExit(f"{out}: saved units do not match the partition; DONE not written")
    if partition in ("smoke", "gate") and not (out / "paths.json").exists():
        measure_paths(scorer, partition, units, recs, out)
    write_atomic(out / "DONE.json", {"n": len(units), "peak_gb": scorer.peak_gb(),
                                     "scores_sha256": hashlib.sha256(sp.read_bytes()).hexdigest()})
    (out / "PARTIAL.json").unlink(missing_ok=True)
    print(f"{model} {partition}: DONE ({time.time() - t0:.0f}s)", flush=True)
    return 0


def measure_paths(scorer, partition: str, units: list, recs: dict, out: Path) -> None:
    """Numerical noise on neutral prompts: the single-sequence score against a right-padded pair; in the smoke also
    against the model cast to bf16 (single sequence and padded pair). Every pair is saved."""
    sel = []
    for c, fams in K.COMPONENTS.items():
        us = [u for u in units if u.comp == c and (partition == "smoke" or not is_fit(u.i))]
        sel += [(u, f) for f in fams for u in us[:K.N_SMOKE if partition == "smoke" else K.PATH_STATES]]
    msgs = [m for u, f in sel for m in prompts_of(u.spec, "neutral", f)]
    base = [x for u, f in sel for x in handover_scores(recs[u.uid], u, f, "neutral")[0]]
    res = {"states": [[u.uid, f] for u, f in sel], "single": base, "padded_pair": [x[0] for x in scorer.second_path(msgs)]}
    res["kind"] = [q[0] for u, f in sel for q in WO.questions(u.spec.task, PR.FAMILIES[f].final)]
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
