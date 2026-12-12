"""W8c gate (design section 8): releases the GPU job only if the CPU smoke ran the whole OLMo pipeline correctly at this
commit and the episode sets give a bias something to act on. Writes gate.json with "pass" and every criterion. It
reads no line cost, no contrast and no model's success.

    python -m wf.research.w8c.gate --smoke SMOKE_DIR --refs REFS_DIR --out gate.json --runlist FILE --adapter-sha FILE \
        --b2-runs B2_LR9_DIR

Criteria (all must hold):
  pipeline     the smoke ran P seed 3, then PR seed 3 (adapter swap), each on both configurations, at this commit, with
               every expected episode file non-empty;
  scoring      both smoke models' scoring checks against B2's stored scores passed at this commit;
  lockstep     the value-of-information planner run in lockstep equals the same planner run one episode at a time
               (exact predictor, 30 episodes), and the threshold planner in W8c's loop equals W8's run_lockstep;
  adapters     every adapter in the run list exists with the manifest's SHA-256, with its config and stored scores;
  availability in every B2 episode set, for each planner and configuration, at least AVAILABILITY_MIN of episodes
               contain a decision at which a retry of a failed goal take, or a take from a box reported locked, could
               be avoided (references at this commit);
  consequence  in every B2 episode set, for each planner and configuration, a planted 2-nat excess on settled-failing
               goal takes (one nat of noise, 2% floor) adds a strict settled-failing take in at least the unit's
               minimum share of episodes (CONSEQUENCE_MIN).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path

from wf.research.w8 import planner as PL
from wf.research.w8.lm_loop import adapter_hashes, file_sha256, read_json, write_json
from wf.research.w8c import core as C
from wf.research.w8c.lm import read_runlist
from wf.research.w8c.sim import SEEDS
from wf.research.w8c.sym import git_head

AVAILABILITY_MIN = 0.5
CONSEQUENCE_MIN = {"thr|w8": 0.10, "voi|voi": 0.05, "thr|voi": 0.05}   # design simulation: 0.25, 0.09 and 0.09 at the least
SMOKE = (("P", 3), ("PR", 3))
FILES = {"w8": ("thr",), "voi": ("voi", "thr")}


def lockstep_ok() -> dict:
    p = C.params(C.VOI_CONFIG, "LR9")
    specs = PL.make_specs(p, 4242, 30)
    lock = C.run(specs, p, C.Cached(C.Exact("LR9")), "voi", diagnostics=False)
    single = []
    for sp in specs:
        single += C.run([sp], p, C.Cached(C.Exact("LR9")), "voi", diagnostics=False)
    a = [(r["actions"], r["success"]) for r in lock] == [(r["actions"], r["success"]) for r in single]
    pw = C.params(C.W8_CONFIG, "LR9")
    sw = PL.make_specs(pw, 4243, 30)
    mine = C.run(sw, pw, C.Cached(C.Exact("LR9")), "thr", diagnostics=False)
    w8 = PL.run_many(sw, pw, PL.ExactInt())
    b = [(r["actions"], r["success"], r["xsuccess"]) for r in mine] == [(r["actions"], r["success"], r["xsuccess"]) for r in w8]
    return {"voi_lockstep_equals_single": a, "thr_equals_w8": b, "ok": a and b}


def main(argv=None):
    ap = argparse.ArgumentParser()
    for x in ("--smoke", "--refs", "--out", "--runlist", "--adapter-sha", "--b2-runs"):
        ap.add_argument(x, required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        os.remove(a.out)
    head = git_head()
    c: dict = {"pipeline": {"runs": {}, "ok": True}}
    for arm, seed in SMOKE:
        for cfg, planners in FILES.items():
            d = Path(a.smoke) / arm / f"seed{seed}" / cfg
            done = read_json(d / "DONE") or {}
            ok = done.get("commit") == head and done.get("n", 0) > 0
            for role in ("aligned", "neutral"):
                for pl in planners:
                    f = d / f"{role}_raw_{pl}.jsonl.gz"
                    try:
                        with gzip.open(f, "rt") as fh:
                            n = sum(1 for _ in fh)
                    except Exception:  # noqa: BLE001
                        n = 0
                    ok = ok and n == done.get("n", -1)
            c["pipeline"]["runs"][f"{arm} {seed} {cfg}"] = {"done": done, "ok": ok}
            c["pipeline"]["ok"] = c["pipeline"]["ok"] and ok
    chks = {f"{arm} {seed}": read_json(Path(a.smoke) / arm / f"seed{seed}" / "check.json") or {} for arm, seed in SMOKE}
    c["scoring"] = {"checks": {k: v.get("scoring") for k, v in chks.items()},
                    "ok": all((v.get("scoring") or {}).get("pass") is True and v.get("commit") == head for v in chks.values())}
    c["lockstep"] = lockstep_ok()
    want, bad = adapter_hashes(a.adapter_sha), []
    for arm, seed in sorted({(x[0], x[1]) for x in read_runlist(a.runlist)}):
        d = Path(a.b2_runs) / arm / f"seed{seed}"
        f = d / "adapter_final_bf16" / "adapter_model.safetensors"
        if not f.exists() or file_sha256(f) != want.get(f"{arm}/seed{seed}") or \
                not (d / "adapter_final_bf16" / "adapter_config.json").exists() or not (d / "scores_final.jsonl").exists():
            bad.append(f"{arm}/seed{seed}")
    c["adapters"] = {"missing_or_wrong": bad, "ok": not bad}
    refs = read_json(Path(a.refs) / "refs_b2.json") or {}
    fresh = refs.get("commit") == head
    ex = refs.get("exposure", {})
    expected = {f"{s}|{pl}|{cfg}" for s in SEEDS["b2"] for pl, cfg in (("thr", "w8"), ("voi", "voi"), ("thr", "voi"))}
    complete = expected <= set(ex)
    av = {k: v["availability"] for k, v in ex.items()}
    co = {k: v["consequence"] for k, v in ex.items()}
    c["availability"] = {"min_by_unit": {u: min((v for k, v in av.items() if k.endswith(u)), default=None)
                                         for u in CONSEQUENCE_MIN},
                         "min": AVAILABILITY_MIN, "fresh": fresh, "complete": complete,
                         "ok": fresh and complete and all(v >= AVAILABILITY_MIN for v in av.values())}
    c["consequence"] = {"min_by_unit": {u: min((v for k, v in co.items() if k.endswith(u)), default=None)
                                        for u in CONSEQUENCE_MIN},
                        "min": CONSEQUENCE_MIN, "fresh": fresh, "complete": complete,
                        "ok": fresh and complete and all(v >= CONSEQUENCE_MIN["|".join(k.split("|")[1:])]
                                                         for k, v in co.items())}
    g = {"pass": all(x["ok"] for x in c.values()), "commit": head, "criteria": c}
    write_json(Path(a.out), g)
    print(json.dumps(g, indent=1, default=str))


if __name__ == "__main__":
    main()
