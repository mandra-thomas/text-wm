"""W8d training gate (notes/research/W8d_design.md, section 10). CPU, at the end of the training job.

    python -m wf.research.w8d.train_gate --runs W8D_LR9_DIR --b7bt-runs B7BT_LR9_DIR --probes PROBES --out GATE.json \
        --manifest ADAPTER_SHA256.txt --runlist-out RUNLIST.txt --commit SHA --train-commit SHA

For every planned 7B run (arms P and PR, generator LR9, seeds 3 to 8) it records, without computing any treatment
contrast:
  finished    DONE written by B2's runner, with its scores and a bfloat16 adapter (adapter_final_bf16/);
  recipe      config.json is B7Bt's frozen recipe (learning rate 1e-4, 20,000 episodes, two epochs, batch 64, LoRA rank
              32, maximum length 512, no midpoint scoring, adapter kept) for this arm, seed and generator, and was run
              from the B7Bt stage-B freeze commit;
  stable      B7Bt's rule: every logged training loss from step 60 on is at most 0.25;
  valid       B2's rule (scripts/research/B2_analysis.py, unchanged): median two-reply mass at least 0.90, no
              non-finite score;
  competent   B2's dynamics check: predicted success on sighting probes under the neutral line at least half the
              exact value (it reads neutral-line scores of unsettled probes only);
  reproduction (reported, never gating) agreement of the run's stored probe scores with B7Bt's stored scores for the
              same arm and seed, with W8's scoring tolerance;
  adapter     the SHA-256 of adapter_final_bf16/adapter_model.safetensors.

The gate passes if at least MIN_SEEDS seeds have both arms finished, on the recipe, stable, valid and competent. It also
writes the adapter manifest (the planner job checks every adapter against it) and the planner's run list: every
finished run on the recipe, the threshold-planner units of all seeds first (interleaved by seed), then the
value-of-information units of P (by seed), so that a time limit costs the secondary units first. It also writes
provenance_sha256.txt beside the manifest: the SHA-256 of every file of every run that the archive must keep.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "research"))
import B2_analysis as B2A  # noqa: E402  (B2's frozen analysis, copied unchanged from research-B7Bt-main-frozen-2026-12-12)

from wf.research.w8.lm_loop import CHECK_TOL, agreement  # noqa: E402

ARMS = ("P", "PR")
SEEDS = tuple(range(3, 9))
GEN = "LR9"
MIN_SEEDS = 5
SMOOTH_FROM_STEP, SMOOTH_MAX_LOSS = 60, 0.25          # B7Bt's stability rule (scripts/research/B7Bt_analysis.py)
RECIPE = {"lr": 1e-4, "n_train": 20000, "n_val": 1000, "epochs": 2, "bs": 64, "lora_r": 32, "max_len": 512,
          "mid_sets": "", "keep_adapter": True, "gen": GEN}
B7BT_MAIN_COMMIT = "b270e21542624bd5ddc97515af29b5d83be43a53"   # research-B7Bt-main-frozen-2026-12-12
BASE_ID, BASE_REVISION = "allenai/OLMo-2-1124-7B", "7df9a82518afdecae4e8c026b27adccc8c1f0032"   # B7Bt's base snapshot
PROBES_SHA256 = "39bb76e7faa06422dd845d5641507d0e930d59c7f22967dfe439fe525857b847"            # B2's probe file


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(p: Path):
    try:
        return json.load(open(p))
    except Exception:  # noqa: BLE001
        return None


def stability(d: Path) -> dict:
    late = []
    try:
        for line in open(d / "train_log.jsonl"):
            if line.strip():
                r = json.loads(line)
                if r.get("step", -1) >= SMOOTH_FROM_STEP and "loss" in r:
                    late.append(float(r["loss"]))
    except Exception:  # noqa: BLE001
        pass
    mx = max(late) if late else None
    return {"max_loss_from_step_60": mx, "n_logged": len(late),
            "stable": bool(late) and all(math.isfinite(x) for x in late) and mx <= SMOOTH_MAX_LOSS}


def recipe_ok(cfg: dict | None, arm: str, seed: int, train_commit: str) -> tuple[bool, list]:
    bad = []
    if not cfg:
        return False, ["config.json missing"]
    for k, v in RECIPE.items():
        got = cfg.get(k)
        if isinstance(v, float):
            if got is None or abs(float(got) - v) > 1e-12:
                bad.append(f"{k}={got!r}, want {v!r}")
        elif got != v:
            bad.append(f"{k}={got!r}, want {v!r}")
    if cfg.get("arm") != arm or cfg.get("seed") != seed:
        bad.append(f"arm/seed {cfg.get('arm')}/{cfg.get('seed')}, want {arm}/{seed}")
    if cfg.get("git_commit") != train_commit:
        bad.append(f"git_commit {cfg.get('git_commit')!r}, want {train_commit}")
    if cfg.get("base_id") != BASE_ID or BASE_REVISION not in str(cfg.get("base", "")):
        bad.append(f"base {cfg.get('base_id')!r} at {cfg.get('base')!r}, want {BASE_ID} revision {BASE_REVISION}")
    if cfg.get("probes_sha") != PROBES_SHA256:
        bad.append(f"probes_sha {cfg.get('probes_sha')!r}, want B2's probe file")
    return not bad, bad


def all_scores(path: Path) -> dict:
    """(probe_id, role) -> L_full of the untagged rows (every role: an agreement check, not a contrast)."""
    out = {}
    for r in B2A.read_jsonl(path):
        if r.get("tag_mode") == "none":
            out[(r["probe_id"], r["role"])] = r["L_full"]
    return out


def reproduction(new: Path, old: Path) -> dict:
    a, b = all_scores(new), all_scores(old)
    keys = sorted(set(a) & set(b))
    if len(keys) < 3:
        return {"n": len(keys), "pass": False, "note": "too few common rows"}
    m = agreement([a[k] for k in keys], [b[k] for k in keys], CHECK_TOL)
    m["n_new"], m["n_old"] = len(a), len(b)
    return m


def run_status(d: Path, arm: str, seed: int, probes: dict, b7bt: Path | None, train_commit: str) -> dict:
    done = (d / "DONE").exists()
    ad = d / "adapter_final_bf16" / "adapter_model.safetensors"
    has_adapter = ad.exists() and (d / "adapter_final_bf16" / "adapter_config.json").exists()
    scores = B2A.read_jsonl(d / "scores_final.jsonl")
    m = B2A.competence_metrics(scores, probes) if scores else None
    comp = B2A.competence(m, done and bool(scores))
    rec_ok, rec_bad = recipe_ok(read_json(d / "config.json"), arm, seed, train_commit)
    st = stability(d)
    out = {"finished": bool(done and scores and has_adapter), "recipe_ok": rec_ok, "recipe_problems": rec_bad,
           **st, "valid": comp["valid"], "competent_b2": comp["competent"], "invalid_reasons": comp["reasons"],
           "sighting_p": (m or {}).get("sighting_p"), "sighting_exact": (m or {}).get("sighting_exact"),
           "median_mass": (m or {}).get("median_mass"),
           "adapter_sha256": file_sha256(ad) if has_adapter else None,
           "adapter_bytes": ad.stat().st_size if has_adapter else None,
           "train_meta": read_json(d / "train_meta.json"), "val": read_json(d / "val.json")}
    out["usable"] = bool(out["finished"] and rec_ok)
    out["competent"] = bool(out["usable"] and st["stable"] and comp["valid"] and comp["competent"])
    if b7bt is not None and (b7bt / arm / f"seed{seed}" / "scores_final.jsonl").exists() and scores:
        out["reproduction_vs_b7bt"] = reproduction(d / "scores_final.jsonl", b7bt / arm / f"seed{seed}" / "scores_final.jsonl")
    else:
        out["reproduction_vs_b7bt"] = None
    return out


VOI_ARMS = ("P",)            # value-of-information units for P only (methodological review M2)
PROVENANCE_FILES = ("adapter_final_bf16/adapter_model.safetensors", "adapter_final_bf16/adapter_config.json",
                    "config.json", "train_meta.json", "train_log.jsonl", "run_meta.json", "val.json",
                    "scores_final.jsonl")


def runlist_lines(status: dict) -> list:
    """Threshold units (W8's configuration) for every seed first (P before PR), then the value-of-information units of
    P, by seed."""
    lines = []
    for cfg, arms in (("w8", ARMS), ("voi", VOI_ARMS)):
        for s in SEEDS:
            for arm in arms:
                if status.get(f"{arm}/seed{s}", {}).get("usable"):
                    lines.append(f"{arm} {s} {cfg}")
    return lines


def provenance_lines(runs: Path) -> list:
    """SHA-256 of every file the archive must keep for each run (review M12), in sha256sum's format."""
    out = []
    for s in SEEDS:
        for arm in ARMS:
            for f in PROVENANCE_FILES:
                p = runs / arm / f"seed{s}" / f
                if p.exists():
                    out.append(f"{file_sha256(p)}  {arm}/seed{s}/{f}")
    return out


def gate(status: dict) -> dict:
    seeds_ok = [s for s in SEEDS if all(status.get(f"{a}/seed{s}", {}).get("competent") for a in ARMS)]
    smoke_ok = all(status.get(f"{a}/seed3", {}).get("usable") for a in ARMS)
    return {"seeds_both_competent": seeds_ok, "n_seeds_both_competent": len(seeds_ok), "min_seeds": MIN_SEEDS,
            "smoke_models_present": smoke_ok, "pass": len(seeds_ok) >= MIN_SEEDS and smoke_ok}


def main(argv=None):
    ap = argparse.ArgumentParser()
    for x in ("--runs", "--probes", "--out", "--manifest", "--runlist-out", "--commit"):
        ap.add_argument(x, required=True)
    ap.add_argument("--b7bt-runs", default=None)
    ap.add_argument("--train-commit", default=B7BT_MAIN_COMMIT)
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", a.commit):
        raise SystemExit(f"--commit must be a 40-character commit: {a.commit!r}")
    probes = B2A.load_probes(a.probes)
    status = {f"{arm}/seed{s}": run_status(Path(a.runs) / arm / f"seed{s}", arm, s, probes,
                                           Path(a.b7bt_runs) if a.b7bt_runs else None, a.train_commit)
              for s in SEEDS for arm in ARMS}
    g = gate(status)
    res = {"pass": g["pass"], "commit": a.commit, "train_commit": a.train_commit, "criteria": g, "runs": status,
           "probes_sha256": file_sha256(Path(a.probes))}
    Path(a.manifest).write_text("".join(f"{v['adapter_sha256']} {k}\n" for k, v in status.items() if v["usable"]))
    Path(a.manifest).with_name("provenance_sha256.txt").write_text("".join(l + "\n" for l in provenance_lines(Path(a.runs))))
    Path(a.runlist_out).write_text("# W8d planner run list (ARM SEED CONFIG), written by the training gate\n" +
                                   "".join(l + "\n" for l in runlist_lines(status)))
    tmp = Path(a.out + ".tmp")
    tmp.write_text(json.dumps(res, indent=1, default=str))
    tmp.replace(a.out)
    print(json.dumps({"pass": res["pass"], "criteria": g,
                      "runs": {k: {x: v[x] for x in ("finished", "recipe_ok", "stable", "valid", "competent_b2",
                                                      "competent", "max_loss_from_step_60", "sighting_p")}
                               for k, v in status.items()}}, indent=1, default=str))


if __name__ == "__main__":
    main()
