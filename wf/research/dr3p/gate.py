"""DR3p machine-checked gate (notes/research/DR3p_design.md, section 10). Written to RUN/lm/gate.json by the GPU job.

Part A, before any model is loaded:
  1. the prepare job's record (REFS/prep_ok.json) exists and was written at this commit, with tests passed;
  2. REFS/version.json matches config.VERSIONS, and the runlist is exactly the version's seeds x arms, seed by seed;
  3. DR3's metrics file has its recorded SHA-256, and every model of the version is recorded competent there;
  4. every adapter of the version exists and matches DR3's manifest;
  5. every seed's episode set exists, reproduces its specification hashes, and has the version's size; the oracle
     references of both planners exist and pair with it episode by episode.
Part B, after the first model's unit:
  6. that model ran (DONE) and its scoring check passed;
  7. the exact-policy-value replay of its cache gives the run's own first action for every episode, both planners and
     both roles (wf.research.dr3p.policy, the analysis's measure);
  8. its measured scoring rate is recorded beside the slowest rate at which the version still completes
     MIN_SEEDS_PRIMARY seeds (a record, not a scientific gate; review finding 17).
A failure stops the GPU job without further work; nothing is retried.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
from pathlib import Path

from wf.research.dr3p import config as K
from wf.research.dr3p import episodes as E
from wf.research.w8 import lm_loop as W8LM


def write(out: Path, rec: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rec = {**rec, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    tmp = out / "gate.json.tmp"
    tmp.write_text(json.dumps(rec, indent=1, default=str))
    os.replace(tmp, out / "gate.json")


def _gz(p: Path) -> list:
    with gzip.open(p, "rt") as f:
        return [json.loads(l) for l in f]


def gate_a(a, manifest: dict) -> dict:
    refs = Path(a.episodes)
    crit: dict = {}
    prep = W8LM.read_json(refs / "prep_ok.json")
    crit["prep"] = {"ok": bool(prep and prep.get("commit") == a.commit and prep.get("tests_passed") is True),
                    "record": prep}
    try:
        from wf.research.dr3p.analysis import read_version
        ver = read_version(refs)
        want = [(s, K.run_order(ver["arms"])) for s in ver["seeds"]]
        from wf.research.dr3p.lm import read_runlist
        got = read_runlist(a.runlist)
        crit["version"] = {"ok": got == want, "version": ver["version"], "runlist_matches": got == want}
    except Exception as e:  # noqa: BLE001
        crit["version"] = {"ok": False, "error": repr(e)}
        ver = None
    raw = Path(a.dr3_metrics).read_bytes() if getattr(a, "dr3_metrics", None) and Path(a.dr3_metrics).exists() else b""
    ok_sha = hashlib.sha256(raw).hexdigest() == K.DR3_METRICS_SHA256
    comp_bad = []
    if ok_sha and ver:
        comp = json.loads(raw)["per_run_competence"]
        comp_bad = [f"{arm}|{s}" for s in ver["seeds"] for arm in ver["arms"] if not comp.get(f"{arm}|{s}", {}).get("competent")]
    crit["dr3_metrics"] = {"ok": ok_sha and not comp_bad, "sha_ok": ok_sha, "not_competent": comp_bad}
    bad = []
    if ver:
        for s in ver["seeds"]:
            for arm in ver["arms"]:
                f = Path(a.dr3_runs) / arm / f"seed{s}" / "adapter_final_bf16" / "adapter_model.safetensors"
                key = f"./D/{arm}/seed{s}/adapter_final_bf16/adapter_model.safetensors"
                if not f.exists() or W8LM.file_sha256(f) != manifest.get(key):
                    bad.append(key)
    crit["adapters"] = {"ok": bool(ver) and not bad, "missing_or_wrong": bad}
    probs = []
    if ver:
        for s in ver["seeds"]:
            for g in sorted({K.GEN_OF_ARM[x] for x in ver["arms"]}):
                try:
                    rec = E.read(refs / "episodes" / g / f"seed{s}.json")
                    if rec["n_per"] != K.N_PER_STRATUM:
                        probs.append(f"{g} seed {s}: {rec['n_per']} per stratum")
                    pairs = E.specs_of(rec)                    # raises if a specification does not reproduce
                    hs = [E.PL.spec_hash(sp, E.params(g)) for _, sp in pairs]
                    for pl in ("voi", "thr"):
                        ref = _gz(refs / "refs" / g / f"seed{s}" / f"oracle_{pl}.jsonl.gz")
                        if [r["spec"] for r in ref] != hs:
                            probs.append(f"{g} seed {s}: oracle {pl} does not pair")
                except Exception as e:  # noqa: BLE001
                    probs.append(f"{g} seed {s}: {e!r}")
    crit["episodes"] = {"ok": bool(ver) and not probs, "problems": probs}
    return {"pass": all(v["ok"] for v in crit.values()), "criteria": crit, "commit": a.commit}


def min_rate(n_arms: int, limit_sec: float, overhead_sec: float = 240.0) -> float:
    """The slowest scoring rate (sequences per second) at which MIN_SEEDS_PRIMARY complete seeds fit the job limit."""
    per_model_seq = 2 * 2 * K.N_PER_STRATUM * K.SEQ_PER_EPISODE_ROLE
    usable = max(1.0, limit_sec - overhead_sec - K.MIN_SEEDS_PRIMARY * n_arms * K.MODEL_OVERHEAD_SEC)
    return K.MIN_SEEDS_PRIMARY * n_arms * per_model_seq / usable


def gate_b(r, arm: str, seed: int, a) -> dict:
    import numpy as np
    from wf.research.dr3p import policy as PV
    from wf.research.dr3p.lm import read_cache
    from wf.research.w8c import core as C
    udir = r.out / arm / f"seed{seed}"
    crit: dict = {}
    done = W8LM.read_json(udir / "DONE") == {"commit": r.commit}
    meta = W8LM.read_json(udir / "run_meta.json") or {}
    crit["first_model"] = {"ok": bool(done and meta.get("scoring_check", {}).get("pass")),
                           "scoring_check": meta.get("scoring_check"), "status": "done" if done else "not done"}
    mism = []
    if done:
        gen = K.GEN_OF_ARM[arm]
        rec = E.read(Path(a.episodes) / "episodes" / gen / f"seed{seed}.json")
        specs = [s for _, s in E.specs_of(rec)]
        p = E.params(gen)
        for role in K.ROLES:
            cache = read_cache(udir / f"{role}_cache.jsonl.gz")
            pred = C.Cached(PV.FromCache(cache, role))
            for pl in ("voi", "thr"):
                path = _gz(udir / f"{role}_{pl}.jsonl.gz")
                fa = [tuple(x) for _, x in PV.episode_values(pred, specs, p, pl)]
                n = sum(1 for x, y in zip(fa, path) if x != tuple(y["actions"][0]))
                if n:
                    mism.append(f"{role} {pl}: {n} first actions differ")
    crit["replay"] = {"ok": done and not mism, "mismatches": mism}
    rates = [meta.get(f"rate_{role}", {}).get("seq_per_sec") for role in K.ROLES]
    rates = [x for x in rates if x]
    limit = (a.stop_at - float(os.environ.get("DR3P_JOB_START", time.time()))) if a.stop_at else None
    n_arms = len(json.loads((Path(a.episodes) / "version.json").read_text())["arms"])
    need = min_rate(n_arms, limit) if limit else None
    crit["rate_record"] = {"ok": True, "measured_seq_per_sec": float(np.mean(rates)) if rates else None,
                           "min_for_8_seeds": need,
                           "flag_below": bool(rates and need and float(np.mean(rates)) < need)}
    return {"pass": crit["first_model"]["ok"] and crit["replay"]["ok"], "criteria": crit}
