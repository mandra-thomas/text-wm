"""TG preparation (CPU; notes/research/TG_design.md, section 6). No model, no score of a new run.

    python scripts/research/TG_prep.py --plan minimal|full --out TG_ROOT/refs [--dr3-root R] [--dr-root R]

1. Checks DR3's main probe file and DR's (B2's) probe file against their committed SHA-256
   (notes/research/DR3_probes.sha256, notes/research/B2_probes.sha256) and DR3's reference file
   (notes/research/DR3_refs.sha256).
2. Computes the exact references (perfect learner of each arm's data) of TG's arms on both files with
   wf.research.tg.family.data_success_prob, and checks: TG's r0 and rp1 references equal DR3's stored ones (1e-12);
   the inverse-propensity arm's and r0_LR9's equal the probes' interventional references (1e-12); xp1's exact excess is
   minus rp1's.
3. Records the reused inputs (and checks each reused run's config.json: recipe, arm, seed, probe hash): SHA-256 of the stored final score file of every reused run of the plan (DR3's r0, rp1,
   r0_LR9 at the plan's seeds; DR's scratch r0 and rp1 at seeds 0 to 29) and that each run has DONE. A missing run is
   an error (the plan cannot be analysed as designed).
4. Writes version.json (plan, seeds, arms), TG_refs_qwen.json, TG_refs_scratch.json, reused_inputs.json and, last,
   prep_ok.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research.dr import metrics as M  # noqa: E402
from wf.research.tg import config as K  # noqa: E402
from wf.research.tg import family as T  # noqa: E402

ROLES = ("aligned", "other", "neutral")


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def committed(name: str) -> str:
    return (ROOT / "notes" / "research" / name).read_text().split()[0]


def refs_for(probes_path: Path, gen: str, arms: tuple) -> tuple[dict, dict]:
    probes = M.load_probes(probes_path, gen)
    out = {}
    for pid in sorted(probes):
        r = probes[pid]
        hist = [(tuple(a), frozenset(o) if a[0] == "look" else o) for a, o in r["hist"]]
        q = tuple(r["query"])
        out[pid] = {arm: {role: T.data_success_prob(arm, r["cues"][role]["task"], hist, q) for role in ROLES}
                    for arm in arms}
    return probes, out


def check_refs(probes: dict, refs: dict, dr3_refs: dict | None) -> dict:
    """Largest deviation of TG's references from the probes' interventional ones (r0-type arms) and from the stored
    references of the earlier study (r0 and rp1); None where no comparison was made (review C4)."""
    worst_dr3 = 0.0 if dr3_refs is not None else None
    worst_int = 0.0
    n_cmp = 0
    for pid, by_arm in refs.items():
        for arm, d in by_arm.items():
            for role in ROLES:
                if arm in ("rp1w_LR9", "r0_LR9", "r0"):
                    worst_int = max(worst_int, abs(d[role] - M.int_ref(probes[pid], role)))
                if dr3_refs is not None and arm in ("r0", "rp1"):
                    worst_dr3 = max(worst_dr3, abs(d[role] - dr3_refs[pid][arm][role]))   # KeyError if absent
                    n_cmp += 1
    return {"max_dev_from_int": worst_int, "max_dev_from_stored_refs": worst_dr3, "n_stored_compared": n_cmp}


QWEN_RECIPE_KEYS = {"lr": 3e-4, "n_train": 20_000, "epochs": 2, "bs": 64, "lora_r": 32, "base_id": "Qwen/Qwen3-1.7B-Base",
                    "stage": "D", "max_len": 512}
SCRATCH_KEYS = {"lr": 1e-3, "n_train": 20_000, "steps": 2_000, "bs": 128, "rendering": "sym", "config": "ref",
                "platform": "w6-scratch"}


def config_problems(run_dir: Path, want: dict, probes_sha: str, arm: str, seed: int) -> list:
    """A reused run's config.json must carry the recipe TG reproduces, its arm and seed, and the probe file's hash
    (review T8)."""
    try:
        c = json.loads((run_dir / "config.json").read_text())
    except (OSError, ValueError) as e:
        return [f"{run_dir}: config.json unreadable ({e!r})"]
    out = [f"{run_dir}: {k}={c.get(k)!r}, expected {v!r}" for k, v in want.items() if c.get(k) != v]
    if c.get("probes_sha") != probes_sha:
        out.append(f"{run_dir}: probes_sha differs")
    if c.get("arm") != arm or c.get("seed") != seed:
        out.append(f"{run_dir}: arm or seed differs")
    return out


def reused(plan_seeds: list, dr3_root: Path, dr_root: Path, sha3: str, sha2: str) -> dict:
    out, missing, problems = {}, [], []
    for arm in K.QWEN_REUSED_ARMS:
        for s in plan_seeds:
            d = dr3_root / "runs" / "D" / arm / f"seed{s}"
            f = d / "scores_final.jsonl"
            if (d / "DONE").exists() and f.exists():
                out[f"qwen|{arm}|{s}"] = {"path": str(f), "sha256": sha(f)}
                problems += config_problems(d, QWEN_RECIPE_KEYS, sha3, arm, s)
            else:
                missing.append(str(d))
    for arm in K.SCRATCH_REUSED_ARMS:
        for s in K.SCRATCH_SEEDS:
            d = dr_root / "w6" / "runs" / K.SCRATCH_RUNS_SUB / arm / f"seed{s}"
            f = d / "scores_final.jsonl.gz"
            if (d / "DONE").exists() and f.exists():
                out[f"scratch|{arm}|{s}"] = {"path": str(f), "sha256": sha(f)}
                problems += config_problems(d, SCRATCH_KEYS, sha2, arm, s)
            else:
                missing.append(str(d))
    return {"files": out, "missing": missing, "config_problems": problems}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True, choices=sorted(K.PLANS))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dr3-root", type=Path, default=Path(K.DR3_ROOT))
    ap.add_argument("--dr-root", type=Path, default=Path(K.DR_ROOT))
    ap.add_argument("--skip-reused", action="store_true", help="development only: do not look for reused runs")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "prep_ok.json").unlink(missing_ok=True)
    p3, p2 = a.dr3_root / "probes" / "probes.jsonl", a.dr_root / "probes" / "probes.jsonl"
    r3 = a.dr3_root / "probes" / "DR3_refs.json"
    r2 = a.dr_root / "refs" / "DR_refs.json"
    checks = {"dr3_probes": sha(p3) == committed("DR3_probes.sha256"),
              "dr_probes": sha(p2) == committed("B2_probes.sha256"),
              "dr3_refs": sha(r3) == committed("DR3_refs.sha256"),
              "dr_refs": sha(r2) == committed("DR_refs.sha256")}
    if not all(checks.values()):
        raise SystemExit(f"input hash check failed: {checks}")
    dr3_refs = json.loads(r3.read_text())
    dr_refs = json.loads(r2.read_text())
    seeds = list(K.SEED_ORDER[:K.PLANS[a.plan]])
    pr1, ref1 = refs_for(p3, "LR1", ("xp1", "r0", "rp1"))
    pr9, ref9 = refs_for(p3, "LR9", ("rp1_LR9", "rp1w_LR9", "r0_LR9"))
    prs, refs_s = refs_for(p2, "LR1", ("xp1", "r0", "rp1"))
    c1, c9, cs = check_refs(pr1, ref1, dr3_refs), check_refs(pr9, ref9, None), check_refs(prs, refs_s, dr_refs)
    ex = {arm: M.exact_excess(pr1, {k: v[arm] for k, v in ref1.items()}) for arm in ("xp1", "rp1", "r0")}
    ex9 = {arm: M.exact_excess(pr9, {k: v[arm] for k, v in ref9.items()}) for arm in ("rp1_LR9", "rp1w_LR9", "r0_LR9")}
    exs = {arm: M.exact_excess(prs, {k: v[arm] for k, v in refs_s.items()}) for arm in ("xp1", "rp1", "r0")}
    ok = (c1["max_dev_from_int"] < 1e-12 and c1["max_dev_from_stored_refs"] < 1e-12 and c1["n_stored_compared"] > 0
          and c9["max_dev_from_int"] < 1e-12 and cs["max_dev_from_int"] < 1e-12
          and cs["max_dev_from_stored_refs"] < 1e-12 and cs["n_stored_compared"] > 0
          and abs(ex["xp1"] + ex["rp1"]) < 1e-9 and abs(exs["xp1"] + exs["rp1"]) < 1e-9)
    if not ok:
        raise SystemExit(f"reference checks failed: {c1} {c9} {cs} {ex} {exs}")
    (a.out / "TG_refs_qwen.json").write_text(json.dumps({**ref1, **ref9}, sort_keys=True))
    (a.out / "TG_refs_scratch.json").write_text(json.dumps(refs_s, sort_keys=True))
    ru = ({"files": {}, "missing": [], "config_problems": []} if a.skip_reused
          else reused(seeds, a.dr3_root, a.dr_root, sha(p3), sha(p2)))
    (a.out / "reused_inputs.json").write_text(json.dumps(ru, indent=1, sort_keys=True))
    if ru["missing"]:
        raise SystemExit(f"{len(ru['missing'])} reused runs missing, e.g. {ru['missing'][0]}")
    if ru["config_problems"]:
        raise SystemExit(f"{len(ru['config_problems'])} reused runs differ from the recipe, e.g. {ru['config_problems'][0]}")
    ver = {"plan": a.plan, "seeds": seeds, "qwen_new_arms": list(K.QWEN_NEW_ARMS),
           "qwen_reused_arms": list(K.QWEN_REUSED_ARMS), "scratch_seeds": list(K.SCRATCH_SEEDS),
           "exact_excess_qwen": {**ex, **ex9}, "exact_excess_scratch": exs,
           "probe_sha": {"dr3": sha(p3), "dr": sha(p2)}}
    (a.out / "version.json").write_text(json.dumps(ver, indent=1, sort_keys=True))
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    rec = {"commit": commit, "checks": checks, "ref_checks": {"LR1": c1, "LR9": c9, "scratch": cs},
           "sha256": {f: sha(a.out / f) for f in ("TG_refs_qwen.json", "TG_refs_scratch.json", "reused_inputs.json",
                                                   "version.json")}}
    (a.out / "prep_ok.json").write_text(json.dumps(rec, indent=1, sort_keys=True))
    print(json.dumps({"exact_excess_qwen": ver["exact_excess_qwen"], "exact_excess_scratch": exs,
                      "ref_checks": rec["ref_checks"]}, indent=1))


if __name__ == "__main__":
    main()
